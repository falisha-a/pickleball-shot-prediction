#!/usr/bin/env python3
"""
fill_timestamps.py: find when each logged pklshop shot happens in a match video
and write it into games.csv and shots.csv.

How it works
  pklshop's entry_ts is when the annotator *typed* each shot, not a video time.
  The typing gets the order and number of shots right, but runs SLOWER than
  real play (hand-measured on G6: real gaps are ~0.8x the typed gaps, less in
  fast dink exchanges). So the script listens for paddle "pops" in the audio
  and, rally by rally, matches the logged shots to pops in order, expecting
  each real gap to be roughly --tempo times the typed gap but letting the
  sounds decide the exact spacing. Loud pops from the main court count for
  more than faint ones, and a serve is expected to follow a few seconds of
  quiet. Shots with no clear pop get a time interpolated from their neighbours.

What it writes
  shots.csv   contact_sec (seconds in the ORIGINAL YouTube video), align_method
              (pop / interp / manual), shot_class and zone (from your project's
              6 classes and 6 zones, if blank), notes for rallies to check
  games.csv   fps, local_file, file_start_sec, first_serve_sec (if blank),
              game_end_sec, notes
  review/     <game>_rallies.csv  one row per rally, flagged ones marked CHECK
              <game>.srt          subtitles: open the video in VLC with this file
                                  and each shot's label flashes at contact
              <game>_frames/      (with --frames) one labelled image per contact
  A backup of each CSV is saved as *.bak before it is changed.

Typical use
  python fill_timestamps.py --video G10.mp4 --game G10 --first-serve 3534.2

  --first-serve  seconds into the YouTube video where the game's first serve is
                 hit. Strongly recommended: it takes a minute to find by hand.
                 Without it the script searches near the ?t= time in the link
                 and writes its guess to games.csv for you to check.
  --file-start   if your mp4 is only part of the YouTube video (e.g. downloaded
                 with --download-sections), the YouTube time where it starts.
                 Default 0 = the mp4 is the whole video.
  --game         one or more game_ids in this video. If omitted, the script looks
                 for the YouTube id in the file name.

Fixing a flagged rally
  In shots.csv, set contact_sec of any one shot in that rally to the correct
  time (YouTube seconds) and align_method to "manual", then re-run. Manual
  times are kept and used to pin the rest of the rally.

If games.csv / shots.csv don't exist yet, they're created from the pklshop
data (pass --data with the pklshop "datasets" folder, or pip install pklshop).

Needs: ffmpeg and ffprobe on PATH; Python packages numpy, scipy, pandas;
opencv-python only for --frames.
"""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter, minimum_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

# ---------------------------------------------------------------- settings --
# pklshop shot_type code -> project class (codes not listed are left blank)
CLASS_MAP = {
    "D": "dink",
    "tsDrp": "drop", "Res": "drop",          # resets counted as drops: change if you disagree
    "tsDrv": "drive",
    "SP": "speed-up",
    "L": "lob", "tsL": "lob",
    "SE": "serve/return", "R": "serve/return",
}
KITCHEN_FT = 7.0          # kitchen depth from the net
COURT_W, HALF_L = 20.0, 22.0

SR = 22050                # audio analysis sample rate
HOP = 128                 # 5.8 ms analysis step
NEG = -1e18

GAME_COLS = ["game_id", "match_id", "vod_url", "youtube_id", "url_t_sec", "first_serve_sec",
             "game_end_sec", "fps", "local_file", "file_start_sec", "camera_ok", "notes"]
SHOT_COLS = ["shot_id", "rally_id", "game_id", "rally_nbr", "shot_nbr", "player_id", "shot_type",
             "shot_type_orig", "loc_x", "loc_y", "next_loc_x", "next_loc_y", "log_rel_sec",
             "shot_class", "zone", "contact_sec", "align_method", "verified", "hitter_track_id",
             "usable", "notes"]


# ------------------------------------------------------------ CSV handling --
def pklshop_dir(arg):
    if arg:
        return Path(arg)
    try:
        import pklshop
        return Path(pklshop.__file__).parent / "datasets"
    except ImportError:
        sys.exit("games.csv/shots.csv not found. Pass --data with the pklshop 'datasets' "
                 "folder (it has shot.csv, rally.csv, game.csv) so they can be created.")


def build_csvs(data_dir, games_path, shots_path):
    game = pd.read_csv(data_dir / "game.csv")
    shot = pd.read_csv(data_dir / "shot.csv")
    rally = pd.read_csv(data_dir / "rally.csv")
    if not games_path.exists():
        g = game[["game_id", "match_id", "vod_url"]].copy()
        g["youtube_id"] = g.vod_url.str.extract(r"(?:youtu\.be/|v=)([\w-]{11})", expand=False)
        g["url_t_sec"] = pd.to_numeric(g.vod_url.str.extract(r"[?&]t=(\d+)", expand=False))
        for c in GAME_COLS:
            if c not in g:
                g[c] = None
        g[GAME_COLS].to_csv(games_path, index=False)
        print(f"Created {games_path}")
    if not shots_path.exists():
        s = shot.merge(rally[["rally_id", "game_id", "rally_nbr"]], on="rally_id")
        t = pd.to_datetime(s.entry_ts, format="mixed")
        s["log_rel_sec"] = (t - t.groupby(s.game_id).transform("min")).dt.total_seconds().round(3)
        for c in SHOT_COLS:
            if c not in s:
                s[c] = None
        s = s.sort_values(["game_id", "rally_nbr", "shot_nbr"])[SHOT_COLS]
        s.to_csv(shots_path, index=False)
        print(f"Created {shots_path}")


def load_csvs(args):
    gp, sp = Path(args.games), Path(args.shots)
    if not gp.exists() or not sp.exists():
        build_csvs(pklshop_dir(args.data), gp, sp)
    games = pd.read_csv(gp, dtype={"notes": object, "local_file": object, "camera_ok": object})
    shots = pd.read_csv(sp, dtype={"notes": object, "align_method": object, "shot_class": object,
                                   "zone": object, "verified": object, "usable": object})
    for c in GAME_COLS:
        if c not in games:
            games[c] = None
    for c in SHOT_COLS:
        if c not in shots:
            shots[c] = None
    if shots.log_rel_sec.isna().all():
        sys.exit("shots.csv has no log_rel_sec values; recreate it (delete it and re-run with --data).")
    return games, shots


def blank(v):
    return v is None or (isinstance(v, float) and np.isnan(v)) or (isinstance(v, str) and not v.strip())


def shot_class(row):
    code = row.shot_type if not blank(row.shot_type) else row.shot_type_orig
    return CLASS_MAP.get(code) if not blank(code) else None


def zone(row):
    x, y = row.next_loc_x, row.next_loc_y
    if blank(x) or blank(y) or not (0 <= x <= COURT_W and 0 <= y <= HALF_L):
        return None
    side = "left" if x < COURT_W / 3 else ("middle" if x < 2 * COURT_W / 3 else "right")
    return f"{side}-{'kitchen' if y < KITCHEN_FT else 'deep'}"


# ------------------------------------------------------------------ media --
def ffprobe(path, entries, stream=None):
    cmd = ["ffprobe", "-v", "error"] + (["-select_streams", stream] if stream else []) + \
          ["-show_entries", entries, "-of", "csv=p=0", str(path)]
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def media_info(path):
    try:
        dur = float(ffprobe(path, "format=duration"))
    except ValueError:
        sys.exit(f"Couldn't read {path}. Is ffmpeg installed and is it a valid video?")
    fr = ffprobe(path, "stream=avg_frame_rate", "v:0")
    try:
        num, den = fr.split("/")
        fps = float(num) / float(den)
    except (ValueError, ZeroDivisionError):
        fps = 30.0
    return dur, fps


def extract_audio(path, start, dur):
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(path),
           "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0:
        sys.exit(f"ffmpeg failed reading audio: {p.stderr.decode()[:300]}")
    return np.frombuffer(p.stdout, np.float32)


def detect_pops(y, band=(1000, 6000), min_db=8.0):
    """Sharp jumps in high-frequency energy. Returns times (s) and strength (dB jump)."""
    if len(y) < SR:
        return np.array([]), np.array([])
    sos = butter(4, band, btype="band", fs=SR, output="sos")
    yf = sosfiltfilt(sos, y).astype(np.float32)
    n = len(yf) // HOP
    e = (yf[: n * HOP].reshape(n, HOP) ** 2).mean(axis=1)
    edb = 10 * np.log10(e + 1e-12)
    k = 8                                                  # look back ~45 ms
    m = minimum_filter1d(edb, size=k, mode="nearest")
    shift = 1 + k // 2
    prevmin = np.empty_like(edb)
    prevmin[:shift] = edb[0]
    prevmin[shift:] = m[:-shift]
    rise = edb - prevmin
    bg = median_filter(edb, size=int(1.0 * SR / HOP) | 1, mode="nearest")
    score = np.where(edb - bg > min_db * 0.75, rise, 0.0)
    peaks, props = find_peaks(score, height=min_db, distance=max(1, int(0.12 * SR / HOP)))
    return peaks * HOP / SR, props["peak_heights"]


# -------------------------------------------------------------- alignment --
def pop_reward(cs, min_db, ref_db):
    """~3 for a pop as loud as a typical hit on this court, ~0 for faint pops."""
    return 3.0 * np.clip((cs - min_db) / max(ref_db - min_db, 1e-6), 0, 1.2)


def start_prior(d, pred_sigma, pause_pen, symmetric):
    """Cost of the serve landing d seconds after the predicted time.
    Later than predicted: quadratic (the log can't run *behind* the video for long).
    Earlier: quadratic near 0, but capped at a fixed 'annotator paused' cost."""
    q = 0.5 * (d / pred_sigma) ** 2
    if symmetric:
        return q
    return np.where(d >= 0, q, np.minimum(q, pause_pen + 0.02 * np.abs(d)))


def align_rally(r, ct, reward, cs, pred, lo, hi, tempo, tempo_sigma, skip_pen, pred_sigma=0.75,
                pause_pen=3.0, symmetric=False, quiet=2.5, edge_bonus=1.5, max_skip=3, min_gap=0.2):
    """Match logged times r (r[0] = 0) to pop times ct by dynamic programming.
    The rally's serve must fall in [lo, hi]. Returns (candidate index per shot or -1, score)."""
    n, m = len(r), len(ct)
    if m == 0:
        return [-1] * n, -skip_pen * n

    def loud_near(j, mask):
        return np.any(mask & (cs > cs[j] - 6))         # ignore much fainter pops

    before = np.array([loud_near(j, (ct < t - 0.3) & (ct > t - quiet)) for j, t in enumerate(ct)])
    after = np.array([loud_near(j, (ct > t + 0.3) & (ct < t + quiet)) for j, t in enumerate(ct)])
    D = ct[None, :] - ct[:, None]
    valid = D >= min_gap
    best = np.full((n, m), NEG)
    back = np.full((n, m, 2), -1, dtype=int)
    for i in range(n):
        implied = ct - r[i] * tempo                      # serve time implied by matching shot i here
        start = reward - start_prior(implied - pred, pred_sigma, pause_pen, symmetric) - skip_pen * i
        if i == 0:
            start = start + np.where(~before, edge_bonus, 0.0)
        start[(implied < lo) | (implied > hi)] = NEG
        best[i] = start
        for k in range(max(0, i - 1 - max_skip), i):
            if best[k].max() <= NEG / 2:
                continue
            # compare real gap to typed gap as a RATIO: the typing runs slow by a
            # varying factor, so an absolute tolerance doesn't fit
            g = max(r[i] - r[k], 0.3 * (i - k))
            with np.errstate(divide="ignore", invalid="ignore"):
                lq = np.log(np.maximum(D, 1e-3) / g) - np.log(tempo)
            cost = 0.5 * (lq / tempo_sigma) ** 2
            val = best[k][:, None] - cost - skip_pen * (i - k - 1)
            val[~valid] = NEG
            jp = val.argmax(axis=0)
            v = val[jp, np.arange(m)] + reward
            upd = v > best[i]
            best[i][upd] = v[upd]
            back[i][upd, 0] = k
            back[i][upd, 1] = jp[upd]
    end = best - skip_pen * (n - 1 - np.arange(n))[:, None]
    end[n - 1] += np.where(~after, edge_bonus, 0.0)
    i, j = np.unravel_index(np.argmax(end), end.shape)
    score = float(end[i, j])
    out = [-1] * n
    if score <= -skip_pen * n:
        return out, -skip_pen * n
    while i >= 0 and j >= 0:
        out[i] = j
        i, j = back[i, j]
    return out, score


def interp_times(r, t, tempo):
    """Fill unmatched shots: between matched shots, spread in proportion to the
    typed gaps; before the first / after the last, step at `tempo` x typed gap."""
    t = np.asarray(t, dtype=float)
    ok = ~np.isnan(t)
    if not ok.any():
        return t
    ro, to = r[ok], t[ok]
    out = np.interp(r, ro, to)
    out = np.where(r < ro[0], to[0] - (ro[0] - r) * tempo, out)
    out = np.where(r > ro[-1], to[-1] + (r - ro[-1]) * tempo, out)
    return np.where(ok, t, out)


def align_game(g, pops_t, pops_s, start, start_W, args, manual, max_rallies=None):
    """g: one game's shots (sorted). start: local video time of first serve.
    manual: {row index: local time}. Returns per-shot dataframe, rally report, total score."""
    ref_db = float(np.percentile(pops_s, 85)) if len(pops_s) else args.min_db * 2
    rewards = pop_reward(pops_s, args.min_db, ref_db)
    t_out = pd.Series(np.nan, index=g.index)
    meth = pd.Series("none", index=g.index, dtype=object)
    reports, total = [], 0.0
    offset = start - g.log_rel_sec.iloc[0]               # local video time - log time
    prev_end, first = -np.inf, True
    for n_done, (rnbr, grp) in enumerate(g.groupby("rally_nbr", sort=True)):
        if max_rallies is not None and n_done >= max_rallies:
            break
        idx = grp.index.to_numpy()
        log = grp.log_rel_sec.to_numpy(dtype=float)
        r = np.maximum.accumulate(log - log[0])
        pred = log[0] + offset
        man = [(i, manual[ix]) for i, ix in enumerate(idx) if ix in manual]
        symmetric, psig = False, args.pred_sigma
        if man:
            pred = man[0][1] - r[man[0][0]] * args.tempo
            lo, hi = pred - args.manual_window, pred + args.manual_window
            symmetric, psig = True, args.manual_window / 2
        elif first:
            lo, hi = pred - start_W, pred + start_W
            symmetric, psig = True, max(start_W / 2, 0.3)
        else:
            # annotator pauses make the log run long, so the rally can be much EARLIER
            # than predicted, but never before the previous rally ended
            lo = max(pred - args.max_early, prev_end + args.min_rally_gap)
            hi = max(pred + args.max_late, lo + args.max_late)
        first = False
        sel = np.where((pops_t >= lo - 0.5) & (pops_t <= hi + r[-1] + 3.0))[0]
        ct, cs, rw = pops_t[sel], pops_s[sel], rewards[sel]
        match, score = align_rally(r, ct, rw, cs, pred, lo, hi, args.tempo, args.tempo_sigma,
                                   args.skip_penalty,
                                   pred_sigma=psig, pause_pen=args.pause_penalty, symmetric=symmetric)
        total += score
        # a faint pop kept the sequence together, but its time can't be trusted on its own
        match = [j if (j >= 0 and rw[j] >= args.min_pop_score) else -1 for j in match]
        tm = np.array([ct[j] if j >= 0 else np.nan for j in match])
        for i, tmi in man:                               # manual times always win
            tm[i] = tmi
        tv = interp_times(r, tm, args.tempo)
        nm = int(np.sum([j >= 0 for j in match]))
        mean_rw = float(np.mean([rw[j] for j in match if j >= 0])) if nm else 0.0
        why = []
        if nm == 0 and not man:
            why.append("no pops matched")
        elif len(r) >= 2 and nm < 2 and not man:
            why.append("fewer than 2 pops matched")
        if nm and nm / len(r) < args.min_match_frac:
            why.append(f"only {nm}/{len(r)} shots matched a pop")
        if nm and mean_rw < 1.5:
            why.append("matched pops are faint")
        if nm and not man and match[0] < 0:
            why.append("serve pop not found (rally may be shifted by a shot)")
        if not man and not symmetric and nm and pred - tv[0] > 2:
            why.append(f"starts {pred - tv[0]:.0f}s earlier than the log predicts (annotator pause?)")
        hard = [w for w in why if "pause" not in w]
        if nm or man:
            t_out[idx] = tv
            meth[idx] = ["manual" if any(i == mi for mi, _ in man) else ("pop" if j >= 0 else "interp")
                         for i, j in enumerate(match)]
        reports.append(dict(rally_id=grp.rally_id.iloc[0], rally_nbr=rnbr, n_shots=len(r),
                            n_matched=nm, mean_pop_score=round(mean_rw, 2),
                            serve_local_sec=round(tv[0], 3) if (nm or man) else None,
                            flag="CHECK" if why else "", why="; ".join(why)))
        if (nm >= 2 or man) and not hard:
            offset = float(tv[0] - log[0])               # rally STARTS follow the log; spacing inside doesn't
            prev_end = float(tv[-1])
        elif nm:
            prev_end = max(prev_end, float(np.nanmin(tm)))
    return t_out, meth, pd.DataFrame(reports), total


def find_first_serve(g, pops_t, pops_s, lo, hi, args):
    """Try each loud pop in [lo, hi] as the first serve; keep the one that
    explains the first few rallies best."""
    ref_db = float(np.percentile(pops_s, 85)) if len(pops_s) else args.min_db * 2
    rw = pop_reward(pops_s, args.min_db, ref_db)
    cands = pops_t[(pops_t >= lo) & (pops_t <= hi) & (rw >= 1.5)]
    best, best_t = -np.inf, None
    for c in cands:
        *_, score = align_game(g, pops_t, pops_s, c, 0.6, args, {}, max_rallies=args.probe_rallies)
        if score > best:
            best, best_t = score, c
    return best_t


# ----------------------------------------------------------------- output --
def srt_time(t):
    ms = int(round(max(t, 0) * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(rows, path):
    out = []
    for k, row in enumerate(rows.itertuples(), 1):
        label = row.shot_class if not blank(row.shot_class) else (
            row.shot_type if not blank(row.shot_type) else row.shot_type_orig)
        tag = "" if row.align_method in ("pop", "manual") else " (interp)"
        out += [str(k), f"{srt_time(row.local_sec)} --> {srt_time(row.local_sec + 0.6)}",
                f"R{row.rally_nbr} S{row.shot_nbr}: {label}{tag}", ""]
    Path(path).write_text("\n".join(out))


def write_frames(rows, video, fps, outdir, gid):
    import cv2
    outdir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    for row in rows.itertuples():
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(row.local_sec * fps)))
        ok, frame = cap.read()
        if not ok:
            continue
        label = f"R{row.rally_nbr} S{row.shot_nbr} {row.shot_class or ''} [{row.align_method}]"
        for col, w in (((0, 0, 0), 4), ((255, 255, 255), 2)):
            cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, w)
        cv2.imwrite(str(outdir / f"{gid}_R{int(row.rally_nbr):03d}_S{int(row.shot_nbr):02d}.jpg"), frame)
    cap.release()


# ------------------------------------------------------------------- main --
def num(v, default=None):
    try:
        f = float(v)
        return default if np.isnan(f) else f
    except (TypeError, ValueError):
        return default


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="the mp4 for this match")
    ap.add_argument("--game", nargs="+", help="game_id(s) in this video, e.g. G10 G11")
    ap.add_argument("--first-serve", type=float,
                    help="YouTube seconds of the first serve (only with a single --game)")
    ap.add_argument("--file-start", type=float,
                    help="YouTube seconds where your mp4 starts (default: games.csv value, else 0)")
    ap.add_argument("--games", default="games.csv")
    ap.add_argument("--shots", default="shots.csv")
    ap.add_argument("--data", help="pklshop datasets folder (only needed to create the CSVs)")
    ap.add_argument("--review-dir", default="review")
    ap.add_argument("--frames", action="store_true", help="save a labelled image at each contact")
    ap.add_argument("--av-offset", type=float, default=0.0,
                    help="seconds to add if the audio is out of sync with the picture")
    # tuning
    ap.add_argument("--start-window", type=float, default=4.0)
    ap.add_argument("--manual-window", type=float, default=1.5)
    ap.add_argument("--max-early", type=float, default=120.0)
    ap.add_argument("--max-late", type=float, default=8.0)
    ap.add_argument("--min-rally-gap", type=float, default=3.0)
    ap.add_argument("--tempo", type=float, default=0.8,
                    help="real gap / typed gap inside a rally (0.8 = play is 20%% faster than the log)")
    ap.add_argument("--tempo-sigma", type=float, default=0.25,
                    help="how much that ratio may vary from shot to shot (log scale)")
    ap.add_argument("--pred-sigma", type=float, default=0.75,
                    help="how far a rally may drift from its predicted start without a pause (s)")
    ap.add_argument("--pause-penalty", type=float, default=3.0,
                    help="cost of explaining a rally by an annotator pause")
    ap.add_argument("--skip-penalty", type=float, default=1.0)
    ap.add_argument("--min-db", type=float, default=8.0)
    ap.add_argument("--band", type=float, nargs=2, default=[1000, 6000])
    ap.add_argument("--min-match-frac", type=float, default=0.6)
    ap.add_argument("--min-pop-score", type=float, default=1.5,
                    help="pops scoring below this (3 = a typical hit) are not trusted for a shot's time")
    ap.add_argument("--probe-rallies", type=int, default=4)
    args = ap.parse_args()

    video = Path(args.video)
    if not video.exists():
        sys.exit(f"{video} not found")
    games, shots = load_csvs(args)

    gids = args.game
    if not gids:
        ids = [y for y in games.youtube_id.dropna().unique() if y in video.name]
        if not ids:
            sys.exit("Couldn't tell which game(s) this video is. Pass --game, e.g. --game G10.\n"
                     "games.csv lists each game's YouTube link.")
        gids = games.loc[games.youtube_id.isin(ids), "game_id"].tolist()
        print(f"Video matches YouTube id {ids[0]}: games {', '.join(gids)}")
    unknown = [g for g in gids if g not in set(games.game_id)]
    if unknown:
        sys.exit(f"Not in games.csv: {unknown}")
    if args.first_serve is not None and len(gids) > 1:
        sys.exit("--first-serve applies to one game; run games one at a time or fill first_serve_sec in games.csv.")

    dur, fps = media_info(video)
    review = Path(args.review_dir)
    review.mkdir(parents=True, exist_ok=True)
    print(f"{video.name}: {dur / 60:.1f} min, {fps:.2f} fps")

    prev_game_end = None
    for gid in gids:
        gi = games.index[games.game_id == gid][0]
        grow = games.loc[gi]
        file_start = args.file_start if args.file_start is not None else num(grow.file_start_sec, 0.0)
        g = shots[(shots.game_id == gid) & shots.log_rel_sec.notna()].sort_values(["rally_nbr", "shot_nbr"])
        if g.empty:
            print(f"\n{gid}: no shots with log times in shots.csv, skipping.")
            continue
        g = g.copy()
        g["log_rel_sec"] = g.log_rel_sec.astype(float)
        span = g.log_rel_sec.max() - g.log_rel_sec.min()
        print(f"\n{gid}: {len(g)} shots in {g.rally_nbr.nunique()} rallies (log span {span / 60:.1f} min)")

        # where is the first serve (in local mp4 seconds)?
        fs = args.first_serve if args.first_serve is not None else num(grow.first_serve_sec)
        auto = fs is None
        if not auto:
            start, start_W = fs - file_start, args.start_window
            s_lo, s_hi = start - start_W, start + start_W
        else:
            url_t = num(grow.url_t_sec)
            if url_t is not None:
                s_lo, s_hi = url_t - file_start - 30, url_t - file_start + 300
            elif prev_game_end is not None:
                s_lo, s_hi = prev_game_end + 20, prev_game_end + 600
            else:
                s_lo, s_hi = 0.0, min(dur, 900.0)
            s_lo = max(0.0, s_lo)
            print(f"  No first-serve time given; searching {s_lo / 60:.1f}-{s_hi / 60:.1f} min of the mp4.")
        if s_lo > dur:
            print(f"  This mp4 ({dur / 60:.1f} min) ends before where {gid} should start "
                  f"({s_lo / 60:.1f} min). If the mp4 is only a section of the YouTube video, "
                  f"pass --file-start. Skipping.")
            continue

        seg0 = max(0.0, s_lo - 30)
        seg1 = min(dur, s_hi + span * 1.1 + 300)
        print(f"  Reading audio {seg0 / 60:.1f}-{seg1 / 60:.1f} min ...")
        y = extract_audio(video, seg0, seg1 - seg0)
        pt, ps = detect_pops(y, tuple(args.band), args.min_db)
        pt = pt + seg0
        print(f"  {len(pt)} pop candidates")
        if len(pt) < 10:
            print("  Too few pops found; is there audio? Skipping.")
            continue

        if auto:
            found = find_first_serve(g, pt, ps, s_lo, s_hi, args)
            if found is None:
                print("  Couldn't find the first serve. Set first_serve_sec in games.csv. Skipping.")
                continue
            start, start_W = found, 1.0
            print(f"  Best guess for first serve: {found + file_start:.2f} s in the YouTube video "
                  f"({(found + file_start) / 60:.1f} min). Check it!")

        manual = {}
        for ix, row in g.iterrows():
            if row.align_method == "manual" and num(row.contact_sec) is not None:
                manual[ix] = float(row.contact_sec) - file_start - args.av_offset

        t_local, meth, report, _ = align_game(g, pt, ps, start, start_W, args, manual)
        t_local = t_local + args.av_offset

        # ---- write shots
        ok = t_local.notna()
        shots.loc[g.index[ok], "contact_sec"] = (t_local[ok] + file_start).round(3)
        shots.loc[g.index, "align_method"] = meth
        shots.loc[g.index[~ok], "contact_sec"] = np.nan
        old = shots.loc[g.index, "notes"].astype(str).str.startswith("CHECK rally")
        shots.loc[g.index[old.to_numpy()], "notes"] = None      # clear flags from earlier runs
        for _, rp in report[report.flag == "CHECK"].iterrows():
            rows = g.index[g.rally_id == rp.rally_id]
            shots.loc[rows, "notes"] = "CHECK rally: " + rp.why
        cls_blank = shots.loc[g.index, "shot_class"].map(blank)
        shots.loc[g.index[cls_blank], "shot_class"] = g[cls_blank].apply(shot_class, axis=1)
        zone_blank = shots.loc[g.index, "zone"].map(blank)
        shots.loc[g.index[zone_blank], "zone"] = g[zone_blank].apply(zone, axis=1)

        # ---- write games
        games.loc[gi, "fps"] = round(fps, 3)
        games.loc[gi, "local_file"] = str(video)
        games.loc[gi, "file_start_sec"] = file_start
        if auto:
            games.loc[gi, "first_serve_sec"] = round(start + file_start, 2)
        if ok.any():
            games.loc[gi, "game_end_sec"] = round(float(t_local[ok].max()) + file_start + 3, 1)
            prev_game_end = float(t_local[ok].max())
        n_flag = int((report.flag == "CHECK").sum())
        games.loc[gi, "notes"] = "; ".join(x for x in [
            "first serve auto-detected: verify" if auto else "",
            f"{n_flag} rallies flagged (see review/{gid}_rallies.csv)" if n_flag else ""] if x) or None

        # ---- review files
        report.to_csv(review / f"{gid}_rallies.csv", index=False)
        rv = shots.loc[g.index[ok]].copy()
        rv["local_sec"] = t_local[ok]
        write_srt(rv, review / f"{gid}.srt")
        if args.frames:
            write_frames(rv, video, fps, review / f"{gid}_frames", gid)

        c = meth.value_counts()
        print(f"  Shots matched to a pop: {c.get('pop', 0)}, manual: {c.get('manual', 0)}, "
              f"interpolated: {c.get('interp', 0)}, not aligned: {c.get('none', 0)}")
        print(f"  Rallies to check: {n_flag}/{len(report)}"
              + (f"  ({', '.join(report.loc[report.flag == 'CHECK', 'rally_id'].astype(str).head(10))}"
                 f"{' ...' if n_flag > 10 else ''})" if n_flag else ""))

    for p in (Path(args.games), Path(args.shots)):
        shutil.copy(p, p.with_suffix(p.suffix + ".bak"))
    games.to_csv(args.games, index=False)
    shots.to_csv(args.shots, index=False)
    print(f"\nUpdated {args.games} and {args.shots} (backups: *.bak). Review files in {review}/")
    print(f"Tip: open the video in VLC and load {review}/<game>.srt as subtitles to check the timing.")


if __name__ == "__main__":
    main()