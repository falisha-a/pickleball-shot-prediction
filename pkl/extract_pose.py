#!/usr/bin/env python3
"""
extract_pose.py: run a multi-person pose model over a game and save every
player's body keypoints, frame by frame.

Used two ways:
  * hit_features.py reads pose/<game>.npz to measure wrist speed around each
    sound, so the hit classifier can see who is swinging.
  * Your shot-prediction model needs the same keypoints in the second before
    each contact; this file already has them (or run with --around-contacts to
    process only those windows).

  python extract_pose.py --video M2.mp4 --game G6
  python extract_pose.py --video M2.mp4 --game G6 --start 2140 --end 2400
  python extract_pose.py --video M2.mp4 --game G6 --around-contacts 1.5

Range: --start/--end (YouTube s); default is the game's span in shots.csv
(contact_sec), else first_serve_sec .. game_end_sec from games.csv.

Output pose/<game>.npz
  t         (F,)          frame time, YouTube s
  boxes     (F, N, 5)     x1, y1, x2, y2, confidence in video pixels (0 = no person)
  kpts      (F, N, 17, 3) COCO keypoints x, y, confidence
  frame_hw  (2,)          video height, width
People are the N largest detections in each frame (players are bigger than
the crowd in a broadcast view); they are NOT tracked across frames.

Speed: measured ~2.7 frames/s on this PC's CPU with the nano model, so a
whole 20-minute game (36k frames) takes ~3.5 h. Use --around-contacts, a
--start/--end range, or --stride 2-3, or a GPU. At 640x360 the far-side players
are ~20 px tall and are often missed: download 720p/1080p if you can, and try
--imgsz 1280 (finds small people better, ~3-4x slower).
Needs: pip install ultralytics (downloads the model weights on first use).
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import fill_timestamps as FT


def game_range(gid, games, shots):
    s = shots[(shots.game_id == gid)].contact_sec.dropna()
    if len(s):
        return float(s.min()) - 5, float(s.max()) + 5
    row = games[games.game_id == gid].iloc[0]
    a, b = FT.num(row.first_serve_sec), FT.num(row.game_end_sec)
    if a is None or b is None:
        sys.exit(f"Don't know where {gid} is in the video: pass --start and --end (YouTube s).")
    return a - 5, b + 5


def windows_around(times, w):
    times = np.sort(np.asarray(times, float))
    out = []
    for t in times:
        if out and t - w <= out[-1][1]:
            out[-1][1] = t + w
        else:
            out.append([t - w, t + w])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--game", required=True)
    ap.add_argument("--file-start", type=float, help="YouTube s where the mp4 starts (default: games.csv, else 0)")
    ap.add_argument("--start", type=float)
    ap.add_argument("--end", type=float)
    ap.add_argument("--around-contacts", type=float, metavar="SEC",
                    help="only frames within SEC of each contact_sec in shots.csv")
    ap.add_argument("--model", default="yolo11n-pose.pt",
                    help="ultralytics pose model; yolo11s-pose.pt is more accurate, ~2x slower")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--max-people", type=int, default=6)
    ap.add_argument("--stride", type=int, default=1, help="use every n-th frame")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--games", default="games.csv")
    ap.add_argument("--shots", default="shots.csv")
    ap.add_argument("--out", help="default pose/<game>.npz")
    a = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("pip install ultralytics")
    games = pd.read_csv(a.games)
    shots = pd.read_csv(a.shots)
    if a.game not in set(games.game_id):
        sys.exit(f"{a.game} not in {a.games}")
    fs = a.file_start if a.file_start is not None else \
        FT.num(games.loc[games.game_id == a.game, "file_start_sec"].iloc[0], 0.0)
    if a.around_contacts:
        c = shots[(shots.game_id == a.game)].contact_sec.dropna()
        if not len(c):
            sys.exit(f"No contact_sec for {a.game} yet.")
        spans = windows_around(c, a.around_contacts)
    else:
        lo, hi = game_range(a.game, games, shots)
        spans = [[a.start if a.start is not None else lo, a.end if a.end is not None else hi]]

    model = YOLO(a.model)
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"Can't open {a.video}")
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    N = a.max_people
    T, B, K = [], [], []
    total = sum(e - s for s, e in spans)
    done, t_start = 0.0, time.time()

    def flush(frames, times):
        res = model.predict(frames, imgsz=a.imgsz, conf=a.conf, classes=[0], verbose=False)
        for r, tt in zip(res, times):
            b = np.zeros((N, 5), np.float32)
            k = np.zeros((N, 17, 3), np.float32)
            if r.boxes is not None and len(r.boxes):
                xy = r.boxes.xyxy.cpu().numpy()
                cf = r.boxes.conf.cpu().numpy()
                kp = r.keypoints.data.cpu().numpy() if r.keypoints is not None else None
                area = (xy[:, 2] - xy[:, 0]) * (xy[:, 3] - xy[:, 1])
                top = np.argsort(-area)[:N]
                b[: len(top), :4] = xy[top]
                b[: len(top), 4] = cf[top]
                if kp is not None:
                    k[: len(top)] = kp[top]
            T.append(tt)
            B.append(b)
            K.append(k)

    for s, e in spans:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, s - fs) * 1000)
        frames, times, n = [], [], 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 + fs
            if t > e:
                break
            n += 1
            if (n - 1) % a.stride:
                continue
            frames.append(f)
            times.append(t)
            if len(frames) == a.batch:
                flush(frames, times)
                frames, times = [], []
                el = time.time() - t_start
                prog = (done + t - s) / total
                print(f"\r  {t:9.1f}s  {prog:5.1%}  {len(T) / el:5.1f} frames/s  "
                      f"~{el / max(prog, 1e-6) - el:5.0f}s left", end="", flush=True)
        if frames:
            flush(frames, times)
        done += e - s
    print()
    out = Path(a.out or Path("pose") / f"{a.game}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, t=np.array(T), boxes=np.array(B, np.float32),
                        kpts=np.array(K, np.float16), frame_hw=np.array([H, W]))
    print(f"{len(T)} frames -> {out}")


if __name__ == "__main__":
    main()
