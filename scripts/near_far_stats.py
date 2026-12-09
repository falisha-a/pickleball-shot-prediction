#!/usr/bin/env python3
"""Near vs far hitter quality for the kept shots of run_shot_pose.py (read-only analysis).

For every kept shot (status ok) it looks at the hitter's track inside the shot's window and reports, per side:
    shots            how many kept shots
    frames_found     % of the window's frames in which the hitter was detected
    wrist_conf/elbow_conf   mean keypoint confidence of both wrists / elbows over detected frames
    wrist_kp_ok      % of detected frames where the wrist keypoint passes the 0.3 confidence used by the features
    jitter_px/jitter_torso   frame-to-frame noise of the wrist: RMS of (position - 3-frame centred mean),
                     in pixels and in torso lengths (shoulder-midpoint to hip-midpoint), valid frames only
    box_h_px         median person-box height (how big the player is in the image)
Usage: python scripts/near_far_stats.py [--runs outputs/shot_pose_final] [--out outputs/near_far_stats.csv]
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=[str(REPO / "outputs" / "shot_pose_final")])
    ap.add_argument("--out", default=str(REPO / "outputs" / "near_far_stats.csv"))
    a = ap.parse_args()
    rows = []
    for run in a.runs:
        for gdir in sorted(Path(run).iterdir()):
            if not (gdir / "pose.npz").exists():
                continue
            M = pd.read_csv(gdir / "shots_manifest.csv"); z = np.load(gdir / "pose.npz")
            t, sp, tid, kp, box = (z[k] for k in ("t", "span_id", "track_id", "kpts", "box"))
            for r in M[(M.status == "ok") & M.hitter_track_id.notna()].itertuples():
                m = (sp == int(r.span_id)) & (tid == int(r.hitter_track_id)) & (t >= r.win_start_used - 1e-6) & (t <= r.win_end_used + 1e-6)
                o = np.argsort(t[m]); K = kp[m][o]; B = box[m][o]
                if len(K) < 4:
                    continue
                jit = []
                for w in (9, 10):
                    p = K[:, w, :2].copy(); p[K[:, w, 2] < 0.3] = np.nan
                    sm = pd.DataFrame(p).rolling(3, center=True, min_periods=3).mean().to_numpy()
                    d = np.linalg.norm(p - sm, axis=1); jit += list(d[np.isfinite(d)])
                L = np.linalg.norm(K[:, 5:7, :2].mean(1) - K[:, 11:13, :2].mean(1), axis=1)
                Lm = float(np.nanmedian(L[(K[:, [5, 6, 11, 12], 2] >= 0.3).all(1)])) if ((K[:, [5, 6, 11, 12], 2] >= 0.3).all(1)).any() else np.nan
                rms = float(np.sqrt(np.mean(np.square(jit)))) if jit else np.nan
                rows.append(dict(game=gdir.name, shot_id=r.shot_id, side=r.hitter_side,
                                 frames_found=100 * len(K) / max(r.n_frames, 1),
                                 wrist_conf=K[:, 9:11, 2].mean(), elbow_conf=K[:, 7:9, 2].mean(),
                                 wrist_kp_ok=100 * (K[:, 9:11, 2] >= 0.3).mean(), jitter_px=rms, jitter_torso=rms / Lm,
                                 box_h_px=float(np.median(B[:, 3] - B[:, 1]))))
    D = pd.DataFrame(rows); D.to_csv(a.out, index=False)
    g = D.groupby("side").agg(shots=("shot_id", "count"), frames_found=("frames_found", "mean"), wrist_conf=("wrist_conf", "mean"),
                              elbow_conf=("elbow_conf", "mean"), wrist_kp_ok=("wrist_kp_ok", "mean"),
                              jitter_px=("jitter_px", "median"), jitter_torso=("jitter_torso", "median"), box_h_px=("box_h_px", "median")).round(3)
    print(g.to_string()); print("\nper game:")
    print(D.groupby(["game", "side"]).agg(shots=("shot_id", "count"), frames_found=("frames_found", "mean"),
                                           wrist_conf=("wrist_conf", "mean"), jitter_torso=("jitter_torso", "median")).round(3).to_string())


if __name__ == "__main__":
    main()
