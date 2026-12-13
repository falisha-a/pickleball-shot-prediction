#!/usr/bin/env python3
"""Mark a video's court once: click the 4 court corners, saved to configs/cameras.json (keyed by YouTube id).

    python scripts/mark_court.py G23                  # grabs a frame from the game's video, opens a click window
    python scripts/mark_court.py G23 --t 120          # use the frame at 120 s of the downloaded clip (default 60)
    python scripts/mark_court.py G23 --image f.png    # mark on an existing screenshot instead
    python scripts/mark_court.py G23 --corners 0.33,0.17,0.70,0.17,0.90,0.81,0.09,0.83   # no window (normalised x,y)

Click the corners of the playing area (the outer pickleball court lines) in this order:
    1 far-left   2 far-right   3 near-right   4 near-left      (u = undo last click, Enter/Space = save, q = quit)
Use a frame from the normal wide broadcast view (not a replay or close-up). Court polygon, net line and far-court
crop are derived from the corners by run_shot_pose.py (see camera_from_corners there). A preview with the player
area (green), net line (yellow) and far crop (cyan) is saved next to the config so you can check it.
Several games from the same video share one entry (G4, G5, G6 all use video yLAuSzRr9ls).
"""
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_shot_pose as R  # noqa: E402

LABELS = ["1 far-left", "2 far-right", "3 near-right", "4 near-left"]


def get_frame(game, t, pkl):
    row = pd.read_csv(Path(pkl) / "games.csv").query("game_id == @game")
    if row.empty:
        sys.exit(f"{game} not in {pkl}/games.csv")
    yt = str(row.youtube_id.iloc[0]); start = row.url_t_sec.iloc[0]; start = 0.0 if pd.isna(start) else float(start)
    start = float(row.first_serve_sec.iloc[0]) if pd.notna(row.first_serve_sec.iloc[0]) else start
    import get_game as GG
    clip = REPO / "data" / f"{game}_mark.mp4"
    if not clip.exists():
        print(f"downloading a short clip of {game} from {start + t:.0f}s to mark the court ...")
        GG.download_section(yt, start + t, start + t + 4, clip)
    cap = cv2.VideoCapture(str(clip)); ok, fr = cap.read()
    if not ok:
        sys.exit("could not read a frame")
    return yt, fr


def preview(frame, corners):
    H, W = frame.shape[:2]
    poly, net, fc = R.camera_from_corners(corners)
    im = frame.copy()
    x0, x1, y0, y1 = R.COURT_GATE_FT
    # outline of the player area, walked in small steps and kept to points on screen (it can run behind the camera)
    edge = [[x, y0] for x in np.linspace(x0, x1, 20)] + [[x1, y] for y in np.linspace(y0, R.COURT_FT[1], 20)]
    edge += [[x, R.COURT_FT[1]] for x in np.linspace(x1, x0, 20)] + [[x0, y] for y in np.linspace(R.COURT_FT[1], y0, 20)]
    cv2.polylines(im, [(np.clip(R.court_to_image(corners, edge), -0.5, 1.5) * [W, H]).astype(np.int32)], True, (0, 255, 0), 2)
    n0, n1 = R.court_to_image(corners, [[0, 22], [R.COURT_FT[0], 22]]) * [W, H]
    cv2.line(im, tuple(n0.astype(int)), tuple(n1.astype(int)), (0, 255, 255), 2)
    cv2.rectangle(im, (int(fc[0] * W), int(fc[1] * H)), (int(fc[2] * W), int(fc[3] * H)), (255, 255, 0), 2)
    cv2.polylines(im, [(np.array(corners) * [W, H]).astype(np.int32)], True, (0, 0, 255), 2)
    cv2.putText(im, "red=marked court  green=player area  yellow=net  cyan=far crop", (10, 30), 0, 0.8, (255, 255, 255), 2)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("game"); ap.add_argument("--t", type=float, default=60.0)
    ap.add_argument("--image"); ap.add_argument("--corners"); ap.add_argument("--youtube-id")
    ap.add_argument("--pkl", default=str(REPO / "pkl")); ap.add_argument("--config", default=str(R.CAMERA_CONFIG))
    a = ap.parse_args()
    if a.image:
        frame = cv2.imread(a.image); yt = a.youtube_id or str(pd.read_csv(Path(a.pkl) / "games.csv").query("game_id == @a.game").youtube_id.iloc[0])
    else:
        yt, frame = get_frame(a.game, a.t, a.pkl)
    H, W = frame.shape[:2]
    if a.corners:
        v = [float(x) for x in a.corners.split(",")]; corners = [[v[i], v[i + 1]] for i in range(0, 8, 2)]
    else:
        pts, win = [], f"mark court {a.game}: " + ", ".join(LABELS)
        def draw():
            im = frame.copy()
            for i, (x, y) in enumerate(pts):
                cv2.circle(im, (x, y), 6, (0, 0, 255), -1); cv2.putText(im, LABELS[i], (x + 8, y - 8), 0, 0.7, (0, 255, 255), 2)
            if len(pts) > 1: cv2.polylines(im, [np.array(pts)], len(pts) == 4, (0, 0, 255), 2)
            cv2.putText(im, f"click: {LABELS[len(pts)] if len(pts) < 4 else 'Enter = save, u = undo'}", (10, 30), 0, 0.9, (255, 255, 255), 2)
            cv2.imshow(win, im)
        def click(e, x, y, *_):
            if e == cv2.EVENT_LBUTTONDOWN and len(pts) < 4: pts.append((x, y)); draw()
        cv2.namedWindow(win); cv2.setMouseCallback(win, click); draw()
        while True:
            k = cv2.waitKey(50) & 0xFF
            if k == ord("u") and pts: pts.pop(); draw()
            elif k in (13, 32) and len(pts) == 4: break
            elif k == ord("q"): sys.exit("cancelled, nothing saved")
        cv2.destroyAllWindows(); corners = [[x / W, y / H] for x, y in pts]
    cfg_path = Path(a.config); cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    cfg[yt] = {"note": f"marked for {a.game}", "corners": [[round(x, 4), round(y, 4)] for x, y in corners]}
    cfg_path.write_text(json.dumps(cfg, indent=2))
    prev = cfg_path.parent / f"{yt}_court_preview.png"; cv2.imwrite(str(prev), preview(frame, corners))
    print(f"saved {cfg_path} entry for video {yt}; check the preview: {prev}")


if __name__ == "__main__":
    main()
