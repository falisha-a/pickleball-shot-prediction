#!/usr/bin/env python3
"""Pose + tracking over a whole game video, independent of shot times (cut shots from the tracks later).

    python scripts/run_full_pose.py --game G35
    python scripts/run_full_pose.py --game G30 --start 1593        # G30 shares its video with G28

Every frame at 30 fps (every other frame of a 60 fps video), full frame + upscaled far-court crop, camera geometry from
configs/cameras.json. Writes outputs/full_pose/<game>/chunk_NNNN.npz (one per --chunk seconds) plus the tracker state,
so a restart continues with the same track ids. Reads pkl/games.csv only; shot times are never used.

Each chunk: frames, frame_t, diff (mean gray change from the previous frame, large = camera cut) for every processed
frame; frame, t, track_id, box (4), box_conf, kpts (17, 3) with one row per tracked person per frame."""
import argparse, json, pickle, sys, time, traceback
from pathlib import Path
import cv2, numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_shot_pose as R


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", required=True)
    ap.add_argument("--start", type=float, default=0.0, help="video second to start at")
    ap.add_argument("--end", type=float, help="video second to stop at (default: end of video)")
    ap.add_argument("--chunk", type=float, default=30.0)
    ap.add_argument("--model", default="yolo11m-pose.pt")
    ap.add_argument("--imgsz", type=int, default=1920)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out-dir", default=str(R.REPO / "outputs" / "full_pose"))
    a = ap.parse_args()
    games = pd.read_csv(R.REPO / "pkl" / "games.csv").set_index("game_id")
    yt = str(games.youtube_id[a.game])
    desc = R.use_camera(yt)
    if desc is None:
        sys.exit(f"no camera entry for {yt}; run scripts/mark_court.py {a.game}")
    video = json.loads((R.DATA / "games" / f"{a.game}.json").read_text())["video"]
    cap = cv2.VideoCapture(video)
    fps, total = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = R.frame_step(fps)
    first = int(a.start * fps) // step * step
    last = total if a.end is None else min(total, int(a.end * fps))
    per = int(round(a.chunk * fps)) // step * step
    n_chunks = int(np.ceil((last - first) / per))
    out = Path(a.out_dir) / a.game; out.mkdir(parents=True, exist_ok=True)
    meta = dict(game=a.game, youtube_id=yt, video=video, fps=fps, step=step, first_frame=first, last_frame=last,
                frames_per_chunk=per, n_chunks=n_chunks, camera=desc, corners=R.CORNERS, model=a.model,
                imgsz=a.imgsz, conf=a.conf)
    old = out / "meta.json"
    if old.exists() and json.loads(old.read_text()) != json.loads(json.dumps(meta)):
        sys.exit(f"{old} was made with different settings; move the folder away before rerunning")
    old.write_text(json.dumps(meta, indent=1))
    print(f"{a.game}: {desc}\n{n_chunks} chunks of {a.chunk:.0f}s, step {step}", flush=True)

    from ultralytics import YOLO
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.basetrack import BaseTrack
    model = YOLO(a.model)
    tracker, prev, t0, failed = None, None, time.time(), []
    for c in range(n_chunks):
        part, state = out / f"chunk_{c:04d}.npz", out / f"chunk_{c:04d}.state.pkl"
        if part.exists() and state.exists():
            tracker, prev = None, None
            continue
        try:
            if tracker is None:                                   # continue from the previous chunk's tracker
                ps = out / f"chunk_{c - 1:04d}.state.pkl"
                if c and ps.exists():
                    s = pickle.loads(ps.read_bytes()); tracker, prev, BaseTrack._count = s["tracker"], s["prev"], s["count"]
                else:
                    tracker, prev = R.make_tracker(), None
            lo, hi = first + c * per, min(first + (c + 1) * per, last)
            cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
            F, D, rows = [], [], []
            for i in range(lo, hi):
                if not cap.grab():
                    break
                if i % step:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    continue
                g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.float32)
                F.append(i); D.append(0.0 if prev is None else float(np.abs(g - prev).mean())); prev = g
                B, C, K = R.detect_with_far_crop(model, frame, "mps", a.conf, a.imgsz)
                tr = tracker.update(Boxes(np.c_[B, C, np.zeros(len(C))].astype(np.float32).reshape(-1, 6),
                                          frame.shape[:2]), frame)
                if len(tr):
                    idx = tr[:, -1].astype(int)
                    rows.append((np.full(len(tr), i), tr[:, 4].astype(np.int32), tr[:, :4], tr[:, 5], K[idx]))
            cat = lambda k, shape: np.concatenate([r[k] for r in rows]) if rows else np.zeros(shape)
            frame_col = cat(0, (0,)).astype(np.int64)
            tmp = out / f"chunk_{c:04d}.tmp.npz"
            np.savez_compressed(tmp, frames=np.array(F, np.int64), frame_t=np.array(F) / fps, diff=np.array(D, np.float32),
                                frame=frame_col, t=frame_col / fps, track_id=cat(1, (0,)).astype(np.int32),
                                box=cat(2, (0, 4)).astype(np.float32), box_conf=cat(3, (0,)).astype(np.float32),
                                kpts=cat(4, (0, 17, 3)).astype(np.float32))
            state.write_bytes(pickle.dumps(dict(tracker=tracker, prev=prev, count=BaseTrack._count)))
            tmp.replace(part)
            print(f"{a.game} chunk {c + 1}/{n_chunks} done: {len(F)} frames, {(time.time() - t0) / 60:.1f} min elapsed",
                  flush=True)
        except KeyboardInterrupt:
            raise
        except Exception:
            traceback.print_exc()
            print(f"{a.game} chunk {c + 1}/{n_chunks} FAILED", flush=True)
            failed.append(c); tracker, prev = None, None
    if failed:
        sys.exit(f"{len(failed)} chunks failed: {failed}")
    (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"{a.game} FINISHED", flush=True)


if __name__ == "__main__":
    main()
