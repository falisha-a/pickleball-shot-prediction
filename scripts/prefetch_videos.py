#!/usr/bin/env python3
"""Download, BEFORE any pose work, the video of every target game and verify the part the game needs.

    python scripts/prefetch_videos.py --game G35 G22 G28

Whole videos go to data/full/<youtube_id>.mp4 (games sharing a video share the file); data/games/<game>.json records
which file a game uses. Checks per game: the file opens, every frame from 5 s before the first contact to 5 s after the
last one decodes, and a seek lands on the same picture ffmpeg shows at that time. Exit code 1 if any game failed."""
import argparse, json, subprocess, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import get_game as GG
import run_shot_pose as R

FULL, META = R.DATA / "full", R.DATA / "games"
PAD = 5.0


def verify(path: Path, start: float, end: float):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"{path} does not open")
    fps, total = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    if total / fps < end:
        raise RuntimeError(f"video is {total / fps:.0f}s long, the game needs up to {end:.0f}s")
    # seek accuracy at a late point of the game: OpenCV's frame (used by the pose run) vs ffmpeg's frame at that time
    t = start + 0.9 * (end - start)
    i = int(round(t * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, a = cap.read()
    raw = subprocess.run([GG.find_tool("ffmpeg"), "-v", "error", "-ss", f"{i / fps - 0.5 / fps:.4f}", "-i", str(path),
                          "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
    if not ok or len(raw) != a.size:
        raise RuntimeError(f"could not read the frame at {t:.0f}s")
    diff = float(np.abs(a.astype(np.int16) - np.frombuffer(raw, np.uint8).reshape(a.shape)).mean())
    if diff > 3.0:
        raise RuntimeError(f"seek check failed at {t:.0f}s (mean pixel difference {diff:.1f})")
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
    want, n = int((end - start) * fps), 0
    while n < want and cap.grab():
        n += 1
    cap.release()
    if n < want - fps:
        raise RuntimeError(f"only {n / fps:.0f}s of {end - start:.0f}s decode")
    return fps, n, diff


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", nargs="+", required=True)
    ap.add_argument("--pkl", default=str(R.REPO / "pkl"))
    a = ap.parse_args()
    games = pd.read_csv(Path(a.pkl) / "games.csv").set_index("game_id")
    META.mkdir(parents=True, exist_ok=True)
    failed = {}
    for g in a.game:
        try:
            M = R.build_manifest(g, Path(a.pkl), 1.0, 0.5)
            E = M[M.status == "eligible"]
            yt = str(games.youtube_id[g])
            start, end = max(0.0, E.win_start.min() - PAD), E.win_end.max() + PAD
            path, meta = FULL / f"{yt}.mp4", META / f"{g}.json"
            meta.unlink(missing_ok=True)
            if not path.exists():
                print(f"{g}: downloading {yt} ...", flush=True)
                GG.download_full(yt, path)
            fps, n, diff = verify(path, start, end)
            meta.write_text(json.dumps(dict(youtube_id=yt, video=str(path), start=0.0, fps=fps)))
            print(f"{g}: OK  {n / fps:.0f}s of the game decode ({start:.0f}-{end:.0f}s), {fps:.2f} fps, seek diff "
                  f"{diff:.2f}, file {path.stat().st_size / 1e6:.0f} MB", flush=True)
        except Exception as e:                      # report every failure, not only the first
            failed[g] = str(e)
            print(f"{g}: FAILED  {e}", flush=True)
    print("\nFAILED: " + json.dumps(failed, indent=1) if failed else "\nALL VIDEOS OK")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
