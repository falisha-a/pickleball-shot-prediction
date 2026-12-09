#!/usr/bin/env python3
"""
hit_features.py: describe every audio "pop" so a classifier can tell paddle
hits from ball bounces, other courts and the crowd.

For each pop (sharp jump in 1-6 kHz energy, same detector as fill_timestamps.py):
  audio     how loud, how sharp, which frequencies, how fast it dies away
  context   how crowded with other pops the moment is, whether it's the loudest
            nearby, gaps to its neighbours
  view      whether the broadcast shows the usual wide court view
  pose      (if pose/<game>.npz exists, from extract_pose.py) how fast the
            fastest wrist on the near / far side of the net is moving around
            the pop. A real hit comes with a swing; a bounce or a pop from the
            next court doesn't.
  ball      (if --ball-csv is given) how sharply a tracked ball changes
            direction at the pop

Library use (train_hit_model.py, fill_timestamps.py --hit-model):
  compute_features(video, file_start, t0, t1, game_id) -> DataFrame, one row per pop
  hit_probability(model_path, video, file_start, times, game_id) -> array

Command line, to look at the features of a stretch of video:
  python hit_features.py --video M2.mp4 --game G6 --start 2140 --end 2200 --out f.csv
All times are YouTube seconds; --file-start as in fill_timestamps.py.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

import fill_timestamps as FT

HERE = Path(__file__).resolve().parent
POSE_DIR = HERE / "pose"
BANDS = [(300, 1000), (1000, 3000), (3000, 6000), (6000, 10000)]
NET_Y = 0.33          # in the wide view, players whose feet are above this fraction
                      # of the frame height are on the far side of the net
# COCO keypoints used for swings
L_WRIST, R_WRIST = 9, 10


# ------------------------------------------------------------------ audio --
def _band_energy(y, sr, block):
    """Energy per band in blocks of `block` samples: (bands, blocks)."""
    out = []
    n = len(y) // block
    for lo, hi in BANDS:
        hi = min(hi, sr / 2 * 0.95)
        sos = butter(4, (lo, hi), btype="band", fs=sr, output="sos")
        yf = sosfiltfilt(sos, y).astype(np.float32)
        out.append((yf[: n * block].reshape(n, block) ** 2).mean(axis=1))
    return np.stack(out)


def _win_mean(cum, a, b):
    """mean of a signal over [a, b) samples, from its cumulative sum; a, b arrays."""
    n = cum.shape[-1] - 1
    a = np.clip(a, 0, n)
    b = np.clip(np.maximum(b, a + 1), 0, n)
    return (cum[..., b] - cum[..., a]) / np.maximum(b - a, 1)


def audio_features(y, seg0, t, s):
    """y: mono audio at FT.SR starting at local time seg0; t: pop local times; s: strengths."""
    sr = FT.SR
    block = sr // 1000                                     # ~1 ms
    e = _band_energy(y, sr, block)
    cum = np.concatenate([np.zeros((e.shape[0], 1)), np.cumsum(e, axis=1)], axis=1)
    k = np.round((t - seg0) * sr / block).astype(int)
    ms = lambda x: int(round(x * sr / 1000 / block))       # noqa: E731
    pre = _win_mean(cum, k - ms(60), k - ms(10))
    on = _win_mean(cum, k - ms(5), k + ms(20))
    post = _win_mean(cum, k + ms(25), k + ms(80))
    db = lambda x: 10 * np.log10(x + 1e-12)                # noqa: E731
    f = {"strength": s}
    tot_on = on.sum(axis=0)
    f["level_db"] = db(tot_on)
    for i, (lo, hi) in enumerate(BANDS):
        name = f"b{lo // 1000 if lo >= 1000 else lo}"
        f[f"{name}_rise"] = db(on[i]) - db(pre[i])
        f[f"{name}_decay"] = db(post[i]) - db(on[i])
        f[f"{name}_share"] = on[i] / (tot_on + 1e-12)
    return pd.DataFrame(f)


def context_features(t, s):
    """How busy the moment around each pop is."""
    n = len(t)
    f = {}
    for w in (0.4, 1.5, 4.0):
        a = np.searchsorted(t, t - w)
        b = np.searchsorted(t, t + w, side="right")
        f[f"n_pops_{w}s"] = b - a - 1
    loud_rank, rel_local = np.zeros(n), np.zeros(n)
    dt_prev_loud, dt_next_loud = np.full(n, 10.0), np.full(n, 10.0)
    for j in range(n):
        a, b = np.searchsorted(t, [t[j] - 0.6, t[j] + 0.6])
        loud_rank[j] = np.sum(s[a:b] > s[j])               # 0 = loudest within 0.6 s
        a, b = np.searchsorted(t, [t[j] - 30, t[j] + 30])
        rel_local[j] = s[j] - np.percentile(s[a:b], 85)
        lo = np.nonzero(s[:j] >= s[j] - 3)[0]
        hi = np.nonzero(s[j + 1:] >= s[j] - 3)[0]
        if len(lo):
            dt_prev_loud[j] = min(t[j] - t[lo[-1]], 10.0)
        if len(hi):
            dt_next_loud[j] = min(t[j + 1 + hi[0]] - t[j], 10.0)
    f["loud_rank_0.6s"] = loud_rank
    f["strength_vs_local"] = rel_local
    f["dt_prev"] = np.r_[10.0, np.minimum(np.diff(t), 10.0)]
    f["dt_next"] = np.r_[np.minimum(np.diff(t), 10.0), 10.0]
    f["dt_prev_loud"] = dt_prev_loud
    f["dt_next_loud"] = dt_next_loud
    return pd.DataFrame(f)


# ------------------------------------------------------------------- pose --
def load_pose(game_id, pose_dir=POSE_DIR):
    p = Path(pose_dir) / f"{game_id}.npz"
    if not p.exists():
        return None
    d = np.load(p)
    return {k: d[k] for k in d.files}


def wrist_speed(pose):
    """Per frame and person: fastest wrist speed in body heights per second,
    following each person to the nearest box in the previous frame.
    Returns t (YouTube s), speed (F, N), side (F, N): +1 near, -1 far, 0 none."""
    t, box, kp = pose["t"], pose["boxes"].astype(np.float32), pose["kpts"].astype(np.float32)
    H = float(pose["frame_hw"][0])
    F, N = box.shape[:2]
    valid = box[..., 4] > 0
    cx = (box[..., 0] + box[..., 2]) / 2
    foot = box[..., 3]
    hgt = np.maximum(box[..., 3] - box[..., 1], 1.0)
    wr = kp[:, :, [L_WRIST, R_WRIST], :2]                   # (F, N, 2, 2)
    wc = kp[:, :, [L_WRIST, R_WRIST], 2]
    speed = np.full((F, N), np.nan, np.float32)
    for f in range(1, F):
        dt = t[f] - t[f - 1]
        if dt <= 0 or dt > 0.2:
            continue
        for i in np.nonzero(valid[f])[0]:
            prev = np.nonzero(valid[f - 1])[0]
            if not len(prev):
                continue
            d = np.hypot(cx[f - 1, prev] - cx[f, i], foot[f - 1, prev] - foot[f, i])
            j = prev[d.argmin()]
            if d.min() > 0.5 * hgt[f, i]:
                continue
            ok = (wc[f, i] > 0.3) & (wc[f - 1, j] > 0.3)
            if not ok.any():
                continue
            v = np.linalg.norm(wr[f, i] - wr[f - 1, j], axis=1)[ok].max()
            speed[f, i] = v / hgt[f, i] / dt
    side = np.where(valid, np.where(foot > NET_Y * H, 1, -1), 0)
    return t, speed, side


def pose_features(tp, pose_cache):
    """tp: pop times (YouTube s)."""
    t, speed, side = pose_cache
    out = {k: np.full(len(tp), np.nan) for k in
           ("wrist_near", "wrist_far", "wrist_max", "wrist_peak_dt", "wrist_rise", "n_people")}
    for j, x in enumerate(tp):
        a, b = np.searchsorted(t, [x - 0.15, x + 0.10])
        if b - a < 2:
            continue
        sp, sd = speed[a:b], side[a:b]
        for name, m in (("wrist_near", sd == 1), ("wrist_far", sd == -1)):
            v = np.where(m, sp, np.nan)
            if np.isfinite(v).any():
                out[name][j] = np.nanmax(v)
        if np.isfinite(sp).any():
            out["wrist_max"][j] = np.nanmax(sp)
            fi, _ = np.unravel_index(np.nanargmax(sp), sp.shape)
            out["wrist_peak_dt"][j] = t[a + fi] - x
            a0, b0 = np.searchsorted(t, [x - 0.6, x - 0.3])
            base = np.nanmedian(speed[a0:b0]) if b0 > a0 and np.isfinite(speed[a0:b0]).any() else np.nan
            out["wrist_rise"][j] = out["wrist_max"][j] - base
        out["n_people"][j] = (sd != 0).sum(axis=1).max()
    return pd.DataFrame(out)


# ------------------------------------------------------------------- ball --
def ball_features(tp, ball_csv, fps, file_start):
    """TrackNet-style CSV (Frame, Visibility, X, Y), frames counted from the
    start of the same mp4. Turning angle of the ball path at each pop."""
    b = pd.read_csv(ball_csv)
    b = b[b.Visibility > 0]
    bt = b.Frame.to_numpy() / fps + file_start
    xy = b[["X", "Y"]].to_numpy(float)
    ang, spd = np.full(len(tp), np.nan), np.full(len(tp), np.nan)
    for j, x in enumerate(tp):
        a, c = np.searchsorted(bt, [x - 0.12, x + 0.12])
        m = np.searchsorted(bt, x)
        if a >= m or m >= c:
            continue
        v1, v2 = xy[m] - xy[a], xy[c - 1] - xy[m]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1 or n2 < 1:
            continue
        ang[j] = np.degrees(np.arccos(np.clip(v1 @ v2 / (n1 * n2), -1, 1)))
        spd[j] = np.log(n2 / n1)
    return pd.DataFrame({"ball_turn_deg": ang, "ball_speed_change": spd})


# ------------------------------------------------------------------- main --
def compute_features(video, file_start, t0, t1, game_id=None, pose=None, ball_csv=None,
                     fps=None, y=None, seg0=None, view=None, times=None):
    """One row per pop between YouTube times t0 and t1 (or at the given pop
    `times`). y/seg0/view: audio and camera check already read by the caller."""
    video = Path(video)
    if y is None:
        seg0 = max(0.0, t0 - file_start - 5)
        y = FT.extract_audio(video, seg0, (t1 - t0) + 10)
    if times is None:
        pt, ps = FT.detect_pops(y)
        pt = pt + seg0
        keep = (pt >= t0 - file_start) & (pt <= t1 - file_start)
    else:
        allt, alls = FT.detect_pops(y)
        allt = allt + seg0
        pt = np.asarray(times, float) - file_start
        # strength of the caller's pops: from the nearest detection
        ps = alls[np.clip(np.searchsorted(allt, pt), 0, len(allt) - 1)] if len(allt) else np.zeros(len(pt))
        keep = np.ones(len(pt), bool)
    df = pd.concat([audio_features(y, seg0, pt, ps), context_features(pt, ps)], axis=1)
    if view is None:
        view = FT.main_view(video, seg0, len(y) / FT.SR)
    if view is not None:
        vt, vok, vcorr = view
        i = np.clip(np.searchsorted(vt, pt) - 1, 0, len(vt) - 1)
        df["wide_view"] = vok[i].astype(float)
        df["view_corr"] = vcorr[i]
    else:
        df["wide_view"] = np.nan
        df["view_corr"] = np.nan
    if pose is None and game_id:
        pose = load_pose(game_id)
    tp = pt + file_start
    if pose is not None:
        df = pd.concat([df, pose_features(tp, wrist_speed(pose))], axis=1)
    if ball_csv:
        if fps is None:
            fps = FT.media_info(video)[1]
        df = pd.concat([df, ball_features(tp, ball_csv, fps, file_start)], axis=1)
    df.insert(0, "t", np.round(tp, 4))
    return df[keep].reset_index(drop=True)


def hit_probability(model_path, video, file_start, times, game_id=None, y=None, seg0=None,
                    view=None, ball_csv=None):
    """P(paddle hit) for each pop time (YouTube s), from a train_hit_model.py model."""
    import joblib
    m = joblib.load(model_path)
    times = np.asarray(times, float)
    if not len(times):
        return np.zeros(0)
    df = compute_features(video, file_start, times.min(), times.max(), game_id,
                          ball_csv=ball_csv, y=y, seg0=seg0, view=view, times=times)
    X = df.reindex(columns=m["features"]).to_numpy(float)
    return m["model"].predict_proba(X)[:, 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--game", help="game_id, to use pose/<game>.npz")
    ap.add_argument("--start", type=float, required=True, help="YouTube s")
    ap.add_argument("--end", type=float, required=True, help="YouTube s")
    ap.add_argument("--file-start", type=float, default=0.0)
    ap.add_argument("--ball-csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = compute_features(a.video, a.file_start, a.start, a.end, a.game, ball_csv=a.ball_csv)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} pops, {df.shape[1] - 1} features -> {a.out}")


if __name__ == "__main__":
    main()
