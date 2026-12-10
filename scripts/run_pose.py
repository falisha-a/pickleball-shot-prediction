"""Run YOLO11-pose + ByteTrack on a video; save an overlay video and raw keypoints.

Usage:
    python scripts/run_pose.py data/G23_chunk.mp4
    python scripts/run_pose.py data/G23_chunk.mp4 --device cpu --model yolo11m-pose.pt

Outputs (in --out-dir, default outputs/pose_test):
    <stem>_pose.mp4   overlay video (boxes, track ids, skeletons)
    <stem>_pose.npz   one row per detection:
        frame     (D,)       int    frame index (0-based)
        track_id  (D,)       int    ByteTrack id, -1 if the tracker didn't assign one
        box       (D, 4)     float  x1, y1, x2, y2 in pixels
        box_conf  (D,)       float  person detection confidence
        kpts      (D, 17, 3) float  COCO keypoints: x, y (pixels), confidence
      plus scalars: n_frames, fps, width, height, device, model
    Load with: d = np.load(path); rows_in_frame_i = d["frame"] == i
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

REPO = Path(__file__).resolve().parents[1]


def mps_matches_cpu(model_path: str, frame: np.ndarray, tol_px: float = 5.0) -> bool:
    """Run one frame on MPS and CPU; True if the keypoints agree.

    Pose on MPS has had bugs that give garbage keypoints without raising an error,
    so compare against CPU instead of trusting the absence of warnings.
    """
    outs = {}
    for dev in ("mps", "cpu"):
        r = YOLO(model_path).predict(frame, device=dev, verbose=False)[0]
        outs[dev] = (r.boxes.xyxy.cpu().numpy(), r.keypoints.data.cpu().numpy())
    (b_m, k_m), (b_c, k_c) = outs["mps"], outs["cpu"]
    if len(b_c) == 0:
        print("  [device check] no people on first frame; can't verify, trusting MPS")
        return True
    if len(b_m) == 0:
        print("  [device check] MPS found no people but CPU did")
        return False
    # Match each CPU detection to the nearest MPS detection by box centre.
    c_c = (b_c[:, :2] + b_c[:, 2:]) / 2
    c_m = (b_m[:, :2] + b_m[:, 2:]) / 2
    nearest = np.linalg.norm(c_c[:, None] - c_m[None], axis=2).argmin(1)
    vis = k_c[:, :, 2] > 0.5  # only compare keypoints CPU is confident about
    err = np.linalg.norm(k_c[:, :, :2] - k_m[nearest, :, :2], axis=2)[vis]
    med = float(np.median(err)) if err.size else 0.0
    print(f"  [device check] people cpu={len(b_c)} mps={len(b_m)}, "
          f"median keypoint diff {med:.2f}px")
    return len(b_m) == len(b_c) and med < tol_px


def choose_device(requested: str, model_path: str, video) -> str:
    """Return the device to use. For "mps", verify it in a child process and fall back to cpu.

    Run in a child process because some torch/macOS combos abort with a native
    NSException on MPS, which Python can't catch and which would kill this process.
    """
    if requested != "mps":
        return requested
    p = subprocess.run([sys.executable, __file__, str(video), "--model", model_path, "--_mps-check"])
    if p.returncode == 0:
        return "mps"
    why = "keypoints disagree with CPU" if p.returncode == 1 else f"crashed (exit {p.returncode})"
    print(f"  MPS {why} -> falling back to cpu")
    return "cpu"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--model", default="yolo11m-pose.pt")
    ap.add_argument("--device", default="mps", help="mps (verified against cpu, falls back) | cpu")
    ap.add_argument("--out-dir", default=str(REPO / "outputs" / "pose_test"))
    ap.add_argument("--conf", type=float, default=0.25, help="detection confidence threshold")
    ap.add_argument("--imgsz", type=int, default=1920,
                    help="inference size; 1920 (full 1080p width) is needed to detect far-court players "
                         "(at 1280 they scored <0.05 conf on G23). ~2.4x slower than 1280")
    ap.add_argument("--_mps-check", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    video = Path(args.video)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, first = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"can't read {video}")

    if args._mps_check:  # child-process mode, see below
        raise SystemExit(0 if mps_matches_cpu(args.model, first) else 1)

    device = choose_device(args.device, args.model, video)
    print(f"device={device}  {W}x{H} @ {fps:.2f}fps, {total} frames")

    model = YOLO(args.model)
    writer = cv2.VideoWriter(str(out_dir / f"{video.stem}_pose.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    frames, ids, boxes, confs, kpts = [], [], [], [], []
    t0 = time.time()
    results = model.track(source=str(video), tracker="bytetrack.yaml", persist=True, stream=True,
                          device=device, conf=args.conf, imgsz=args.imgsz, verbose=False)
    n = 0
    for i, r in enumerate(results):
        writer.write(r.plot())  # draws boxes, "id:N person conf", and skeletons
        b = r.boxes
        if len(b):
            frames.append(np.full(len(b), i))
            ids.append(b.id.int().cpu().numpy() if b.id is not None else np.full(len(b), -1))
            boxes.append(b.xyxy.cpu().numpy())
            confs.append(b.conf.cpu().numpy())
            kpts.append(r.keypoints.data.cpu().numpy())
        n = i + 1
        if n % 300 == 0:
            print(f"  {n}/{total} frames  ({n / (time.time() - t0):.1f} fps)")
    writer.release()

    cat = lambda xs, shape: np.concatenate(xs) if xs else np.zeros(shape)
    npz = out_dir / f"{video.stem}_pose.npz"
    np.savez_compressed(
        npz,
        frame=cat(frames, (0,)).astype(np.int32),
        track_id=cat(ids, (0,)).astype(np.int32),
        box=cat(boxes, (0, 4)).astype(np.float32),
        box_conf=cat(confs, (0,)).astype(np.float32),
        kpts=cat(kpts, (0, 17, 3)).astype(np.float32),
        n_frames=n, fps=fps, width=W, height=H, device=device, model=args.model,
    )
    print(f"done: {n} frames in {time.time() - t0:.0f}s -> {out_dir}")


if __name__ == "__main__":
    main()
