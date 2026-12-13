#!/usr/bin/env python3
"""PROPOSE serve contact times from full-video pose tracks + audio. Proposals only: nothing is written to pkl/.

    python scripts/propose_serves.py --game G35        # needs outputs/full_pose/G35 (run_full_pose.py)

A candidate is an audio pop where a player standing just behind a baseline swings with the wrist below the shoulder
(underhand). It scores higher in a serve formation (server's partner and receiver deep, receiver's partner forward),
with everyone still and no swings just before. One candidate per rally is then chosen, in order: the video has dead
time cut out, so the gap between two serves may be shorter than in the game log but not longer.

Writes outputs/proposed_serves/<game>.csv and one contact sheet per rally in outputs/proposed_serves/<game>/
(top row: proposed time -1.0, -0.4, 0, +0.4, +1.2 s, server boxed; bottom row: the current contact_sec)."""
import argparse, json, os, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_shot_pose as R
sys.path.append(str(R.REPO / "pkl"))
import fill_timestamps as FT                     # read-only use of the team's audio pop detector

FPS = 30.0
os.environ["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"   # fill_timestamps calls "ffmpeg"


def load_tracks(pose_dir, corners, wh):
    z = [np.load(f) for f in sorted(pose_dir.glob("chunk_[0-9]*.npz")) if ".tmp" not in f.name]
    d = {k: np.concatenate([x[k] for x in z]) for k in ("t", "track_id", "box", "kpts")}
    kp, box = d["kpts"], d["box"]
    ankles = (kp[:, 15:17, 2] >= 0.3).all(1)
    feet = np.where(ankles[:, None], kp[:, 15:17, :2].mean(1), np.c_[(box[:, 0] + box[:, 2]) / 2, box[:, 3]])
    ft = R.image_to_court(corners, feet / np.array(wh))
    P = pd.DataFrame(dict(t=d["t"], tid=d["track_id"], x=ft[:, 0], y=ft[:, 1], speed=np.nan, wrist_low=np.nan))
    x0, x1, y0, y1 = R.COURT_GATE_FT
    on = ((P.x >= x0) & (P.x <= x1) & (P.y >= y0) & (P.y <= y1)).to_numpy()
    torso = np.linalg.norm(kp[:, 5:7, :2].mean(1) - kp[:, 11:13, :2].mean(1), axis=1)
    for _, ix in P[on].groupby("tid").indices.items():
        i = np.flatnonzero(on)[ix]
        i = i[np.argsort(d["t"][i])]
        if len(i) < 10:
            continue
        t, h = d["t"][i], max(3.2 * float(np.median(torso[i])), 1.0)
        best, low = np.full(len(i), np.nan), np.full(len(i), np.nan)
        for w, sh in ((9, 5), (10, 6)):
            p = kp[i, w, :2] - kp[i, sh, :2]
            p[~((kp[i, w, 2] >= 0.3) & (kp[i, sh, 2] >= 0.3))] = np.nan
            q = pd.DataFrame(p).rolling(3, center=True, min_periods=2).mean().to_numpy()
            v = np.r_[np.nan, np.linalg.norm(np.diff(q, axis=0), axis=1) / np.maximum(np.diff(t), 1e-3) / h]
            v[np.r_[True, np.diff(t) >= 2.5 / FPS]] = np.nan
            faster = np.nan_to_num(v, nan=-1) > np.nan_to_num(best, nan=-1)
            best = np.where(faster, v, best)
            low = np.where(faster, p[:, 1] / np.maximum(torso[i], 5), low)   # >0: wrist below shoulder, in torso lengths
        P.loc[i, "speed"], P.loc[i, "wrist_low"] = best, low
    return P[on].sort_values("t").reset_index(drop=True), d


def candidates(P, pops, strength):
    T = P.t.to_numpy()
    win = lambda a, b: P.iloc[np.searchsorted(T, a):np.searchsorted(T, b)]
    out = []
    for p, s in zip(pops, strength):
        now = win(p - 0.18, p + 0.18)
        if now.empty:
            continue
        g = now.groupby("tid").agg(speed=("speed", "max"), low=("wrist_low", "median"), x=("x", "median"), y=("y", "median"))
        # server: just behind a baseline of THIS court (the far limit keeps out players on the court behind)
        deep = g[(g.y.between(39, 52) | g.y.between(-5, 4.5)) & g.x.between(-2, 22) & (g.speed >= 0.7) & (g.low >= 0.2)]
        if deep.empty:
            continue
        sid = (deep.speed.clip(upper=3) / 3 + deep.low.clip(upper=1.2)).idxmax(); sv = deep.loc[sid]
        near = bool(sv.y > 22)
        pre = win(p - 1.5, p - 0.15)
        pre = pre[pre.x.between(-4, 24) & pre.y.between(-8, 52)]
        pos = pre.groupby("tid")[["x", "y"]].median()
        same = pos[((pos.y > 22) == near) & (pos.index != sid)]
        other = pos[(pos.y > 22) != near]
        server_partner_deep = bool(((same.y >= 36) if near else (same.y <= 8)).any())
        receiver_deep = bool(((other.y <= 8) if near else (other.y >= 36)).any())
        partner_up = bool(((other.y - 22).abs() <= 12).any())
        # near players behind the baseline are often below the frame: a missing near player counts as standing deep
        if near:
            server_partner_deep = server_partner_deep or len(same) == 0
        else:
            receiver_deep = receiver_deep or len(other) < 2
        q = pre.groupby("tid")[["x", "y"]]
        move = (q.quantile(0.9) - q.quantile(0.1)).pow(2).sum(axis=1).pow(0.5)[q.size() >= 10]
        still = float(np.clip(1 - move.median() / 5, 0, 1)) if len(move) else 0.0
        before = win(p - 2.0, p - 0.5).groupby("tid").speed.quantile(0.9)
        quiet = float(np.clip(1.6 - (before.max() if len(before) else 0), -1.0, 1.0))
        later = win(p + 0.7, p + 2.3)
        later = later[(later.y < 22) if near else (later.y > 22)]
        ret = bool(len(later) and later.speed.max() >= 1.2)
        score = (0.5 * min(sv.speed, 3) / 3 + min(sv.low, 1.2) + 1.4 * server_partner_deep + 1.0 * receiver_deep
                 + 0.8 * partner_up + 1.0 * still + 0.6 * quiet + 0.4 * ret + 0.3 * min(s / 20, 1))
        out.append(dict(t=float(p), tid=int(sid), side="near" if near else "far", swing=round(float(sv.speed), 2),
                        wrist_low=round(float(sv.low), 2), server_partner_deep=server_partner_deep,
                        receiver_deep=receiver_deep, partner_up=partner_up, still=round(still, 2),
                        quiet=round(quiet, 2), return_swing=ret, score=float(score)))
    C = pd.DataFrame(out)
    # the server often bounces the ball first (also a pop): prefer the LAST same-side candidate of a run
    again = [bool(((C.t > c.t + 0.15) & (C.t < c.t + 1.5) & (C.side == c.side)).any()) for c in C.itertuples()]
    C["score"] -= 0.9 * np.array(again, float)
    return C


def assign(C, rallies):
    """One candidate (or none) per rally, in time order. The video has dead time cut out, so the video gap between two
    serves may be shorter than the game-log gap but should not be longer."""
    t, n, m = C.t.to_numpy(), len(rallies), len(C)
    unary = np.array([C.score.to_numpy() - 3.5 - 0.004 * np.minimum(np.abs(t - r.csv), 60) for r in rallies])
    best, back = np.full((n, m), -1e9), np.full((n, m), -1, np.int64)
    for i, r in enumerate(rallies):
        best[i] = unary[i]
        for j in range(max(0, i - 8), i):
            q = rallies[j]
            gap = t[None, :] - t[:, None]                                  # [previous candidate, this candidate]
            over = np.maximum(gap - (r.log - q.log) - 2, 0)
            cut = np.maximum((r.log - q.log) - gap - 20, 0)
            val = best[j][:, None] - 0.25 * np.minimum(over, 20) - 0.02 * np.minimum(cut, 60)
            val[gap < q.duration + 2] = -1e9
            k = val.argmax(0); v = val[k, np.arange(m)] + unary[i]
            upd = v > best[i]
            best[i][upd], back[i][upd] = v[upd], j * m + k[upd]
    i, c = np.unravel_index(best.argmax(), best.shape)
    pick = {}
    while True:
        pick[int(i)] = int(c)
        if back[i, c] < 0:
            return pick
        i, c = divmod(int(back[i, c]), m)


class Rally:
    def __init__(self, nbr, g):
        g = g.sort_values("shot_nbr")
        self.nbr, self.csv, self.log = int(nbr), float(g.contact_sec.iloc[0]), float(g.log_rel_sec.iloc[0])
        self.duration = float(g.log_rel_sec.max() - g.log_rel_sec.min())
        self.n_shots = len(g)


def sheet(cap, fps, P, det, path, rally, cand, conf):
    rows = []
    for label, t in (("proposed", None if cand is None else cand.t), ("current", rally.csv)):
        tiles = []
        for off in (-1.0, -0.4, 0.0, 0.4, 1.2):
            img = np.zeros((1080, 1920, 3), np.uint8)
            if t is not None:
                i = int(round((t + off) * fps)); cap.set(cv2.CAP_PROP_POS_FRAMES, max(i, 0)); ok, fr = cap.read()
                if ok:
                    img = fr
                if label == "proposed":
                    m = (det["track_id"] == cand.tid) & (np.abs(det["t"] - (t + off)) <= 0.5 / FPS)
                    for b in det["box"][m][:1].astype(int):
                        cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (0, 255, 255), 4)
            img = cv2.resize(img, (480, 270))
            if off == -1.0:
                txt = f"R{rally.nbr} {label} " + ("none" if t is None else f"{t:.2f}s") + (f" [{conf}]" if label == "proposed" else "")
                cv2.rectangle(img, (0, 0), (330, 24), (0, 0, 0), -1); cv2.putText(img, txt, (4, 17), 0, 0.55, (0, 255, 255), 1)
            else:
                cv2.putText(img, f"{off:+.1f}", (4, 17), 0, 0.5, (255, 255, 255), 1)
            tiles.append(img)
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(path), np.vstack(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", required=True)
    a = ap.parse_args()
    out = R.REPO / "outputs" / "proposed_serves"; sheets = out / a.game; sheets.mkdir(parents=True, exist_ok=True)
    pose_dir = R.REPO / "outputs" / "full_pose" / a.game
    meta = json.loads((pose_dir / "meta.json").read_text())
    cap = cv2.VideoCapture(meta["video"]); fps = cap.get(cv2.CAP_PROP_FPS)
    wh = (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    P, det = load_tracks(pose_dir, meta["corners"], wh)
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    pops, strength = FT.detect_pops(FT.extract_audio(Path(meta["video"]), 0.0, dur))
    C = candidates(P, np.asarray(pops), np.asarray(strength))
    S = pd.read_csv(R.REPO / "pkl" / "shots.csv", low_memory=False)
    S = S[(S.game_id == a.game) & S.contact_sec.notna()]
    rallies = [Rally(n, g) for n, g in S.groupby("rally_nbr")]
    print(f"{len(P)} player detections, {len(pops)} pops, {len(C)} serve candidates, {len(rallies)} rallies", flush=True)
    pick = assign(C, rallies)
    rows = []
    for i, r in enumerate(rallies):
        c = C.iloc[pick[i]] if i in pick else None
        conf, gaps = "none", []
        if c is not None:
            for j in (i - 1, i + 1):                        # how far is the video gap LONGER than the log gap?
                if j in pick:
                    gaps.append(max(abs(C.t.iloc[pick[j]] - c.t) - abs(rallies[j].log - r.log), 0.0))
            formation = c.server_partner_deep and c.receiver_deep and c.partner_up
            ok = bool(gaps) and max(gaps) <= 2.0
            conf = ("high" if formation and ok and c.still >= 0.6 and c.quiet > 0 and c.return_swing else
                    "medium" if formation or (c.receiver_deep and c.server_partner_deep and ok) else "low")
        sheet(cap, fps, P, det, sheets / f"rally_{r.nbr:02d}.png", r, c, conf)
        rows.append(dict(rally_nbr=r.nbr, n_shots=r.n_shots, proposed_sec=None if c is None else round(c.t, 3),
                         confidence=conf, current_sec=r.csv, diff_sec=None if c is None else round(c.t - r.csv, 2),
                         server_side=None if c is None else c.side, log_gap_excess_s=round(max(gaps), 1) if gaps else None,
                         **({} if c is None else {k: c[k] for k in ("swing", "wrist_low", "server_partner_deep",
                                                                  "receiver_deep", "partner_up", "still", "quiet",
                                                                  "return_swing")}),
                         score=None if c is None else round(float(c.score), 2), sheet=f"{a.game}/rally_{r.nbr:02d}.png",
                         eye_check=""))
    D = pd.DataFrame(rows); D.to_csv(out / f"{a.game}.csv", index=False)
    print(D.confidence.value_counts().to_dict())


if __name__ == "__main__":
    main()
