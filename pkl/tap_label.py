#!/usr/bin/env python3
"""
tap_label.py: label paddle contacts by tapping along with the video.

Play the match slowed down and press SPACE each time a paddle hits the ball.
Each tap is moved to the nearest sharp sound ("pop") just before it, which
puts it within a frame or two of the real contact: you only have to say WHICH
sound is a hit, and the sound gives the exact time. Taps are matched to the
game's logged shots in order, so the overlay always shows which shot is next.
For the most exact time, pause, step frame by frame to the contact and press
SPACE: a paused tap is stored at that exact frame, with no snapping.

Works for every game with a video, including G1-G5 (no typed times needed).

  python tap_label.py --video M2.mp4 --game G6
  python tap_label.py --video M2S1.mp4 --game G4 --file-start 66.70 --start 120

Keys
  SPACE   contact (playing: snap to sound; paused: this exact frame)
  p / k   pause / play
  , .     one frame back / forward (also left / right arrow)
  j l     2 s back / forward        J L   10 s back / forward
  [ ]     slower / faster (0.25x .. 1x)
  g       jump to just before the next shot's estimated time (if one exists)
  x       next shot can't be seen: skip it
  r       skip the rest of this rally
  u       undo the last label (and go back to it)
  s       save            q / Esc  save and quit

Output
  labels/<game>_taps.csv  every label, saved after each key press
                          (shot_id, contact_sec, method, tap_sec, snap_dist)
  shots.csv               on quit: contact_sec, align_method ("tap" / "frame"),
                          verified=1 for each labelled shot (backup: shots.csv.bak)
  games.csv               local_file / file_start_sec / fps for the game, if blank
contact_sec is in YouTube seconds (local mp4 time + --file-start).
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import fill_timestamps as FT

SPEEDS = [0.25, 0.5, 0.75, 1.0]
SNAP_WINDOW = 0.15        # s of video either side of where the tap points
REACTION = 0.20           # s of wall-clock reaction time before calibration
KEY_LEFT, KEY_RIGHT = 2424832, 2555904                    # cv2.waitKeyEx on Windows
LABEL_COLS = ["shot_id", "game_id", "rally_nbr", "shot_nbr", "contact_sec", "method",
              "tap_sec", "snap_dist", "speed", "labeled_at"]


class Pops:
    """Audio pops of the video, read a minute at a time as needed (local s)."""

    def __init__(self, video):
        self.video, self.chunks = video, {}

    def around(self, t, w):
        out_t, out_s = [], []
        for k in {int((t - w) // 60), int((t + w) // 60)}:
            if k < 0:
                continue
            if k not in self.chunks:
                y = FT.extract_audio(self.video, max(0.0, k * 60 - 2), 64)
                pt, ps = FT.detect_pops(y)
                pt = pt + max(0.0, k * 60 - 2)
                m = (pt >= k * 60) & (pt < k * 60 + 60)
                self.chunks[k] = (pt[m], ps[m])
            pt, ps = self.chunks[k]
            m = (pt >= t - w) & (pt <= t + w)
            out_t.append(pt[m])
            out_s.append(ps[m])
        return (np.concatenate(out_t), np.concatenate(out_s)) if out_t else (np.zeros(0), np.zeros(0))


class Player:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            sys.exit(f"Can't open {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame, self.t = None, 0.0

    def read(self):
        ok, f = self.cap.read()
        if ok:
            self.frame = f
            self.t = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        return ok

    def seek(self, t):
        self.cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000.0)
        self.read()


def put(img, text, org, scale=0.6, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--game", required=True)
    ap.add_argument("--file-start", type=float,
                    help="YouTube s where the mp4 starts (default: games.csv value, else 0)")
    ap.add_argument("--start", type=float, help="YouTube s to start at (default: after the last label)")
    ap.add_argument("--speed", type=float, default=0.5)
    ap.add_argument("--scale", type=float, default=2.0, help="window size relative to the video")
    ap.add_argument("--games", default="games.csv")
    ap.add_argument("--shots", default="shots.csv")
    ap.add_argument("--labels-dir", default="labels")
    a = ap.parse_args()

    video = Path(a.video)
    games = pd.read_csv(a.games, dtype={"notes": object, "local_file": object, "camera_ok": object})
    shots = pd.read_csv(a.shots, dtype={"notes": object, "align_method": object, "shot_class": object,
                                        "zone": object, "verified": object, "usable": object})
    if a.game not in set(games.game_id):
        sys.exit(f"{a.game} not in {a.games}")
    gi = games.index[games.game_id == a.game][0]
    fs = a.file_start if a.file_start is not None else FT.num(games.loc[gi, "file_start_sec"], 0.0)
    g = shots[shots.game_id == a.game].sort_values(["rally_nbr", "shot_nbr"])
    if g.empty:
        sys.exit(f"No shots for {a.game} in {a.shots}")
    order = g.shot_id.tolist()
    info = g.set_index("shot_id")
    rally_len = g.groupby("rally_nbr").size()

    lab_dir = Path(a.labels_dir)
    lab_dir.mkdir(exist_ok=True)
    lab_path = lab_dir / f"{a.game}_taps.csv"
    labels = pd.read_csv(lab_path) if lab_path.exists() else pd.DataFrame(columns=LABEL_COLS)
    labels = labels[labels.shot_id.isin(order)]

    def next_index():
        done = set(labels.shot_id)
        for i, sid in enumerate(order):
            if sid not in done:
                return i
        return len(order)

    def save():
        labels.to_csv(lab_path, index=False)

    def est_time(sid):
        """the shot's auto-aligned time (local s), if fill_timestamps gave it one"""
        v = FT.num(info.loc[sid, "contact_sec"])
        return None if v is None else v - fs

    pl = Player(video)
    pops = Pops(video)
    speed = min(SPEEDS, key=lambda s: abs(s - a.speed))
    offsets = []                         # (tap - snapped) / speed, to learn your reaction time

    # where to start
    t0 = None
    if a.start is not None:
        t0 = a.start - fs
    else:
        done = labels.dropna(subset=["contact_sec"])
        if len(done):
            t0 = float(done.contact_sec.max()) - fs + 0.5
        elif FT.num(games.loc[gi, "first_serve_sec"]) is not None:
            t0 = FT.num(games.loc[gi, "first_serve_sec"]) - fs - 3
        elif next_index() < len(order) and est_time(order[next_index()]) is not None:
            t0 = est_time(order[next_index()]) - 3
    pl.seek(t0 or 0.0)
    paused = True
    win = f"tap_label {a.game}"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    msg, msg_until = "Paused. Press p to play, SPACE at each paddle contact.", time.time() + 6
    due = time.perf_counter()

    def add_label(sid, t_local, method, tap=None, dist=None):
        nonlocal labels
        row = dict(shot_id=sid, game_id=a.game, rally_nbr=int(info.loc[sid, "rally_nbr"]),
                   shot_nbr=int(info.loc[sid, "shot_nbr"]),
                   contact_sec=None if t_local is None else round(t_local + fs, 3), method=method,
                   tap_sec=None if tap is None else round(tap + fs, 3),
                   snap_dist=None if dist is None else round(dist, 3), speed=speed,
                   labeled_at=pd.Timestamp.now().isoformat(timespec="seconds"))
        labels = pd.concat([labels, pd.DataFrame([row])], ignore_index=True)
        save()

    while True:
        if not paused:
            if not pl.read():
                paused, msg, msg_until = True, "End of video.", time.time() + 5
            due += (1.0 / pl.fps) / speed
        if pl.frame is None:
            break
        ni = next_index()
        sid = order[ni] if ni < len(order) else None

        # ---- draw
        img = cv2.resize(pl.frame, None, fx=a.scale, fy=a.scale)
        H, W = img.shape[:2]
        cv2.rectangle(img, (0, 0), (W, 62), (0, 0, 0), -1)
        put(img, f"{a.game}  t={pl.t + fs:9.3f}s (YouTube)  {speed:g}x  {'PAUSED' if paused else ''}",
            (10, 22))
        if sid is None:
            put(img, "All shots labelled. q to save and quit.", (10, 48), color=(80, 255, 80))
        else:
            r = info.loc[sid]
            code = r.shot_type if not FT.blank(r.shot_type) else r.shot_type_orig
            nr = int(rally_len[r.rally_nbr])
            tag = "SERVE  " if int(r.shot_nbr) == 1 else ""
            put(img, f"NEXT: {tag}rally {int(r.rally_nbr)} shot {int(r.shot_nbr)}/{nr}  "
                     f"{'' if FT.blank(r.player_id) else r.player_id} {'' if FT.blank(code) else code}"
                     f"   [{ni}/{len(order)} done]", (10, 48), color=(80, 255, 255))
        # timeline: +-2 s of pops (grey), labels (green), cursor (red)
        sh = 70
        strip = np.zeros((sh, W, 3), np.uint8)
        pt, ps = pops.around(pl.t, 2.0)
        x_of = lambda tt: int((tt - pl.t + 2.0) / 4.0 * W)            # noqa: E731
        for tt, ss in zip(pt, ps):
            h = int(np.clip((ss - 8) / 25, 0.05, 1) * (sh - 18))
            cv2.line(strip, (x_of(tt), sh - 2), (x_of(tt), sh - 2 - h), (170, 170, 170), 2)
        near = labels.dropna(subset=["contact_sec"])
        near = near[(near.contact_sec - fs - pl.t).abs() < 2]
        for _, lr in near.iterrows():
            x = x_of(lr.contact_sec - fs)
            cv2.line(strip, (x, 0), (x, sh), (60, 220, 60), 2)
            put(strip, f"{int(lr.shot_nbr)}", (x + 3, 14), 0.45, (60, 220, 60))
        cv2.line(strip, (W // 2, 0), (W // 2, sh), (0, 0, 255), 1)
        img = np.vstack([img, strip])
        if time.time() < msg_until:
            put(img, msg, (10, H - 12), 0.6, (80, 255, 80))
        put(img, "SPACE hit  p play  ,/. frame  j/l 2s  [/] speed  g goto  x skip  r skip rally  u undo  q quit",
            (10, img.shape[0] - 8), 0.45, (200, 200, 200))
        cv2.imshow(win, img)

        wait = 1 if paused else max(1, int((due - time.perf_counter()) * 1000))
        key = cv2.waitKeyEx(30 if paused else wait)
        if not paused and time.perf_counter() - due > 0.5:
            due = time.perf_counter()                     # fell behind (seek / slow decode)
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == -1:
            continue
        ch = chr(key) if 0 <= key < 256 else ""

        if key == 32 and sid is not None:                 # SPACE
            if paused:
                add_label(sid, pl.t, "frame")
                msg = f"shot {int(info.loc[sid, 'shot_nbr'])}: frame {pl.t + fs:.3f}"
            else:
                lag = (np.median(offsets[-15:]) if len(offsets) >= 5 else REACTION) * speed
                target = pl.t - lag
                ct, cs = pops.around(target, SNAP_WINDOW)
                if len(ct):
                    j = int(cs.argmax())
                    add_label(sid, float(ct[j]), "tap", tap=pl.t, dist=float(ct[j] - target))
                    offsets.append((pl.t - ct[j]) / speed)
                    msg = f"shot {int(info.loc[sid, 'shot_nbr'])}: snapped {ct[j] - target:+.2f}s"
                else:
                    add_label(sid, target, "tap_nosnap", tap=pl.t)
                    msg = f"shot {int(info.loc[sid, 'shot_nbr'])}: no sound near the tap, kept tap time"
            msg_until = time.time() + 2
        elif ch in ("p", "k"):
            paused = not paused
            due = time.perf_counter()
        elif ch == "," or key == KEY_LEFT:
            paused = True
            pl.seek(pl.t - 1.5 / pl.fps)
        elif ch == "." or key == KEY_RIGHT:
            paused = True
            pl.read()
        elif ch in "jlJL" and ch:
            pl.seek(pl.t + {"j": -2, "l": 2, "J": -10, "L": 10}[ch])
            due = time.perf_counter()
        elif ch in ("[", "]"):
            i = SPEEDS.index(speed) + (1 if ch == "]" else -1)
            speed = SPEEDS[int(np.clip(i, 0, len(SPEEDS) - 1))]
            msg, msg_until = f"speed {speed:g}x", time.time() + 2
        elif ch == "g" and sid is not None:
            e = est_time(sid)
            if e is None:
                msg, msg_until = "no estimated time for this shot", time.time() + 2
            else:
                pl.seek(e - 2)
                due = time.perf_counter()
        elif ch == "x" and sid is not None:
            add_label(sid, None, "skip")
            msg, msg_until = "skipped one shot", time.time() + 2
        elif ch == "r" and sid is not None:
            rn = info.loc[sid, "rally_nbr"]
            for s2 in order[ni:]:
                if info.loc[s2, "rally_nbr"] != rn:
                    break
                add_label(s2, None, "skip")
            msg, msg_until = f"skipped the rest of rally {int(rn)}", time.time() + 2
        elif ch == "u" and len(labels):
            last = labels.iloc[-1]
            labels = labels.iloc[:-1]
            save()
            if FT.num(last.contact_sec) is not None:
                pl.seek(float(last.contact_sec) - fs - 1.5)
                paused = True
            msg, msg_until = f"undid rally {int(last.rally_nbr)} shot {int(last.shot_nbr)}", time.time() + 2
        elif ch == "s":
            save()
            msg, msg_until = f"saved {lab_path}", time.time() + 2
        elif ch == "q" or key == 27:
            break

    cv2.destroyAllWindows()
    save()
    # ---- copy labels into shots.csv / games.csv
    hit = labels.dropna(subset=["contact_sec"]).drop_duplicates("shot_id", keep="last")
    if len(hit):
        shutil.copy(a.shots, a.shots + ".bak")
        idx = shots.index[shots.shot_id.isin(hit.shot_id)]
        m = hit.set_index("shot_id")
        # labels started empty this session are object dtype; pandas refuses those in a float column
        shots.loc[idx, "contact_sec"] = pd.to_numeric(shots.loc[idx, "shot_id"].map(m.contact_sec)).to_numpy()
        shots.loc[idx, "align_method"] = shots.loc[idx, "shot_id"].map(
            m.method.replace({"tap_nosnap": "tap"})).to_numpy()
        shots.loc[idx, "verified"] = "1"
        shots.to_csv(a.shots, index=False)
        changed = False
        for col, val in (("local_file", str(video)), ("file_start_sec", fs), ("fps", round(pl.fps, 3))):
            if FT.blank(games.loc[gi, col]):
                games.loc[gi, col] = val
                changed = True
        if changed:
            shutil.copy(a.games, a.games + ".bak")
            games.to_csv(a.games, index=False)
    n_skip = int((labels.method == "skip").sum())
    print(f"{len(hit)} contacts and {n_skip} skipped shots in {lab_path}; "
          f"{len(hit)} written to {a.shots}.")
    if offsets:
        print(f"Your reaction time was about {np.median(offsets):.2f} s (used to place the taps).")


if __name__ == "__main__":
    main()
