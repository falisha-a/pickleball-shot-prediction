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

  Rallies are placed for the whole game at once, not one after another: each
  rally gets a list of possible positions, and dynamic programming picks one
  per rally so they stay in order, don't overlap, and fit before the game's
  end. The log's breaks BETWEEN rallies are only a weak hint (capped at
  --gap-cap), because one annotator pause (G6 has an ~8 min one after rally 3)
  used to shift every later rally. If the mp4 is a clip of just one game
  (--file-start > 0), its end is taken as the game's end; otherwise pass
  --game-end. A camera check marks contacts not seen from the usual wide view
  with usable=0 (replays, side cameras).

What it writes
  shots.csv   contact_sec (seconds in the ORIGINAL YouTube video), align_method
              (pop / interp / manual), shot_class and zone (from your project's
              6 classes and 6 zones, if blank), usable (1/0: wide camera view at
              contact), notes for rallies to check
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
  times are kept and used to pin the rest of the rally. Shots labelled with
  tap_label.py (align_method "tap" / "frame") are kept the same way.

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

if shutil.which("ffmpeg") is None:                       # use the ffmpeg build in this folder
    for _b in sorted(Path(__file__).resolve().parent.glob("ffmpeg*/**/bin/ffmpeg*")):
        import os
        os.environ["PATH"] = str(_b.parent) + os.pathsep + os.environ.get("PATH", "")
        break

HAND = ("manual", "tap", "frame")                       # align_method values set by a person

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


def main_view(path, start, dur, fps=4.0, thresh=0.6):
    """Times (s) and True/False: is the broadcast showing its usual wide court view?
    Replays and close-ups replay or hide the hits, and their sounds fool the
    matcher. The wide view is by far the most common shot, so a frame is
    'main' if it looks like the median frame."""
    w, h = 48, 27
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(path),
           "-vf", f"fps={fps},scale={w}:{h},format=gray", "-f", "rawvideo", "-"]
    p = subprocess.run(cmd, capture_output=True)
    fr = np.frombuffer(p.stdout, np.uint8)
    n = len(fr) // (w * h)
    if p.returncode != 0 or n < 10:
        return None
    fr = fr[: n * w * h].reshape(n, w * h).astype(np.float32)
    ref = np.median(fr, axis=0)
    a = fr - fr.mean(axis=1, keepdims=True)
    b = ref - ref.mean()
    corr = (a @ b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b) + 1e-6)
    ok = median_filter(corr > thresh, size=3)            # ignore single odd frames
    return start + np.arange(n) / fps, ok, corr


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


def quiet_flags(ct, cs, quiet=2.5):
    """For each pop: is there a comparably loud pop 0.3-`quiet` s before / after it?"""
    before = np.zeros(len(ct), bool)
    after = np.zeros(len(ct), bool)
    for j, t in enumerate(ct):
        a, b = np.searchsorted(ct, [t - quiet, t - 0.3])
        before[j] = np.any(cs[a:b] > cs[j] - 6)          # ignore much fainter pops
        a, b = np.searchsorted(ct, [t + 0.3, t + quiet])
        after[j] = np.any(cs[a:b] > cs[j] - 6)
    return before, after


def align_rally(r, ct, reward, cs, pred, lo, hi, tempo, tempo_sigma, skip_pen, pred_sigma=0.75,
                pause_pen=3.0, symmetric=False, quiet=2.5, edge_bonus=1.5, max_skip=3, min_gap=0.2,
                flags=None):
    """Match logged times r (r[0] = 0) to pop times ct by dynamic programming.
    The rally's serve must fall in [lo, hi]. Returns (candidate index per shot or -1, score)."""
    n, m = len(r), len(ct)
    if m == 0:
        return [-1] * n, -skip_pen * n
    before, after = flags if flags is not None else quiet_flags(ct, cs, quiet)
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


def place_rally(r, c, pops_t, pops_s, rewards, flags, args, lo=None, hi=None, man=()):
    """Align one rally whose serve is (about) at local time c. Returns a dict, or None."""
    lo = c - 0.15 if lo is None else lo
    hi = c + 0.15 if hi is None else hi
    a, b = np.searchsorted(pops_t, [lo - 0.5, hi + r[-1] * args.tempo * 1.4 + 3.0])
    ct, cs, rw = pops_t[a:b], pops_s[a:b], rewards[a:b]
    fl = (flags[0][a:b], flags[1][a:b])
    psig = max((hi - lo) / 2, 0.1)
    match, score = align_rally(r, ct, rw, cs, (lo + hi) / 2, lo, hi, args.tempo, args.tempo_sigma,
                               args.skip_penalty, pred_sigma=psig, symmetric=True, flags=fl)
    # a faint pop kept the sequence together, but its time can't be trusted on its own
    match = [j if (j >= 0 and rw[j] >= args.min_pop_score) else -1 for j in match]
    tm = np.array([ct[j] if j >= 0 else np.nan for j in match])
    for i, tmi in man:                                    # manual times always win
        tm[i] = tmi
    if np.isnan(tm).all():
        return None
    tv = interp_times(r, tm, args.tempo)
    nm = int(sum(j >= 0 for j in match))
    return dict(score=score, start=float(tv[0]), end=float(tv[-1]), tv=tv, match=match, nm=nm,
                mean_rw=float(np.mean([rw[j] for j in match if j >= 0])) if nm else 0.0)


SERVE_WIN = None
def align_game(g, pops_t, pops_s, s_lo, s_hi, s_pred, game_end, end_known, args, manual,
               rewards=None):
    """Place every rally of a game at once.

    1. For each rally, try each loud pop near where the rally should be as its
       serve, and score how well the rally's logged shots line up with the pops
       that follow (align_rally).
    2. Pick one placement per rally by dynamic programming over the whole game,
       so rallies stay in order, don't overlap, have a believable break between
       them, and the game ends before game_end. The log's gaps BETWEEN rallies
       are only a weak hint, because annotator pauses (G6 has one of ~8 min)
       make them unreliable; capping them stops one pause from shifting every
       later rally.
    s_lo..s_hi: where the first serve may be (local s). s_pred: best guess or None.
    game_end: no rally may start after it. end_known: it is the real end of the game
    (not just the end of the file), so the rallies are spread to fill the time.
    manual: {row index: local time}. Returns per-shot times, methods, rally report."""
    if rewards is None:
        ref_db = float(np.percentile(pops_s, 85)) if len(pops_s) else args.min_db * 2
        rewards = pop_reward(pops_s, args.min_db, ref_db)
    flags = quiet_flags(pops_t, pops_s)
    rallies = list(g.groupby("rally_nbr", sort=True))
    K = len(rallies)
    R, L0, L1, MAN = [], [], [], []
    for _, grp in rallies:
        log = grp.log_rel_sec.to_numpy(dtype=float)
        R.append(np.maximum.accumulate(log - log[0]))
        L0.append(log[0])
        L1.append(log.max())
        MAN.append([(i, manual[ix]) for i, ix in enumerate(grp.index) if ix in manual])
    typed_gap = [None] + [max(L0[k] - L1[k - 1], 0.0) for k in range(1, K)]

    # expected start of each rally: log time with breaks capped, stretched to fit the game
    s0 = s_pred if s_pred is not None else (s_lo + s_hi) / 2
    exp = np.zeros(K)
    for k in range(1, K):
        exp[k] = exp[k - 1] + (L1[k - 1] - L0[k - 1]) * args.tempo + min(typed_gap[k], args.gap_cap)
    scale = 1.0
    if end_known and exp[-1] > 0:
        scale = float(np.clip((game_end - s0 - (L1[-1] - L0[-1]) * args.tempo - 5) / exp[-1], 0.6, 1.4))
    center = s0 + exp * scale

    # ---- candidate placements per rally
    strong = rewards >= args.min_pop_score
    cands = []
    for k in range(K):
        r = R[k]
        if MAN[k]:
            i, t = MAN[k][0]
            p = t - r[i] * args.tempo
            pl = place_rally(r, p, pops_t, pops_s, rewards, flags, args,
                             lo=p - args.manual_window, hi=p + args.manual_window, man=MAN[k])
            cands.append([dict(pl, score=pl["score"] + 50.0)] if pl else [])
            continue
        if k == 0:
            lo, hi = s_lo, s_hi
        else:
            lo, hi = center[k] - args.rally_window, center[k] + args.rally_window
        lo = max(lo, s_lo)
        if game_end is not None:
            hi = min(hi, game_end)
        okw = strong & (pops_t >= lo) & (pops_t <= hi)
        if SERVE_WIN is not None and k > 0 and k < len(SERVE_WIN) and np.isfinite(SERVE_WIN[k]):
            o = SERVE_WIN[k]
            okw = (pops_t >= o - args.sw_before) & (pops_t <= o + args.sw_after)
        cs_t = pops_t[okw]
        out, seen = [], set()
        for c in cs_t:
            pl = place_rally(r, c, pops_t, pops_s, rewards, flags, args)
            if pl is None:
                continue
            key = tuple(pl["match"]) + (round(pl["start"], 2),)
            if key in seen:
                continue
            seen.add(key)
            if k == 0 and s_pred is not None:
                pl["score"] -= 0.5 * ((pl["start"] - s_pred) / max(args.start_window / 2, 0.3)) ** 2
            out.append(pl)
        cands.append(out)

    # ---- choose one placement per rally (a rally may be left out, at a cost)
    def gap_cost(gap, typed):
        expct = float(np.clip(typed * scale, args.min_rally_gap + 3, args.gap_cap))
        q = 0.5 * (np.log(np.maximum(gap, 1e-3) / expct) / args.gap_sigma) ** 2
        # a much longer break than expected can be a timeout or replay: capped cost
        return np.where(gap > expct, np.minimum(q, args.pause_penalty + 0.01 * gap), q)

    miss = [args.skip_penalty * len(R[k]) + 3.0 for k in range(K)]
    best = [np.array([c["score"] for c in cands[k]]) for k in range(K)]
    back = [np.full(len(cands[k]), -1) for k in range(K)]
    backk = [np.full(len(cands[k]), -1) for k in range(K)]
    # rally 0 (or a later rally if the earlier ones are all missing) can start the game
    for k in range(K):
        best[k] = best[k] - sum(miss[:k])
    for k in range(1, K):
        st = np.array([c["start"] for c in cands[k]])
        if not len(st):
            continue
        for kp in range(max(0, k - 1 - args.max_missing), k):
            if not len(cands[kp]):
                continue
            en = np.array([c["end"] for c in cands[kp]])
            gap = st[None, :] - en[:, None]
            val = best[kp][:, None] - gap_cost(gap, L0[k] - L1[kp]) - sum(miss[kp + 1:k])
            val[gap < args.min_rally_gap] = NEG
            jp = val.argmax(axis=0)
            v = val[jp, np.arange(len(st))] + np.array([c["score"] for c in cands[k]])
            upd = v > best[k]
            best[k][upd] = v[upd]
            back[k][upd] = jp[upd]
            backk[k][upd] = kp
    fin_k, fin_j, fin_v = -1, -1, NEG
    for k in range(K):
        if len(best[k]):
            j = int(best[k].argmax())
            v = best[k][j] - sum(miss[k + 1:])
            if v > fin_v:
                fin_k, fin_j, fin_v = k, j, v
    chosen = [None] * K
    k, j = fin_k, fin_j
    while k >= 0 and j >= 0:
        chosen[k] = cands[k][j]
        k, j = backk[k][j], back[k][j]

    # ---- write out
    t_out = pd.Series(np.nan, index=g.index)
    meth = pd.Series("none", index=g.index, dtype=object)
    reports, prev_end = [], None
    for k, (rnbr, grp) in enumerate(rallies):
        pl, r, man = chosen[k], R[k], MAN[k]
        why = []
        if pl is None:
            why.append("rally not found in the audio")
        else:
            nm = pl["nm"]
            if len(r) >= 2 and nm < 2 and not man:
                why.append("fewer than 2 pops matched")
            if nm and nm / len(r) < args.min_match_frac:
                why.append(f"only {nm}/{len(r)} shots matched a pop")
            if nm and pl["mean_rw"] < 1.5:
                why.append("matched pops are faint")
            if not man and pl["match"][0] < 0:
                why.append("serve pop not found (rally may be shifted by a shot)")
            if prev_end is not None and k and typed_gap[k] is not None:
                gap = pl["start"] - prev_end
                if gap > max(2.5 * typed_gap[k] * scale, typed_gap[k] * scale + 30):
                    why.append(f"{gap:.0f}s break before it, log suggests ~{typed_gap[k] * scale:.0f}s")
            t_out[grp.index] = pl["tv"]
            mi = {i for i, _ in man}
            meth[grp.index] = ["manual" if i in mi else ("pop" if jj >= 0 else "interp")
                               for i, jj in enumerate(pl["match"])]
            prev_end = pl["end"]
        reports.append(dict(rally_id=grp.rally_id.iloc[0], rally_nbr=rnbr, n_shots=len(r),
                            n_matched=pl["nm"] if pl else 0,
                            mean_pop_score=round(pl["mean_rw"], 2) if pl else 0.0,
                            serve_local_sec=round(pl["start"], 3) if pl else None,
                            n_candidates=len(cands[k]),
                            flag="CHECK" if why else "", why="; ".join(why)))
    return t_out, meth, pd.DataFrame(reports)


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
    ap.add_argument("--game-end", type=float,
                    help="YouTube seconds by which the game is over (only with a single --game). "
                         "If the mp4 is a clip of just this game, its end is used.")
    ap.add_argument("--games", default="games.csv")
    ap.add_argument("--shots", default="shots.csv")
    ap.add_argument("--data", help="pklshop datasets folder (only needed to create the CSVs)")
    ap.add_argument("--review-dir", default="review")
    ap.add_argument("--frames", action="store_true", help="save a labelled image at each contact")
    ap.add_argument("--no-view-check", action="store_true",
                    help="skip the camera check (it marks shots not hit in the usual wide view)")
    ap.add_argument("--drop-offview-pops", action="store_true",
                    help="ignore pops heard while the wide view is off screen. Only for videos whose "
                         "other views are replays: some broadcasts switch to a live side camera "
                         "mid-rally (M2 does)")
    ap.add_argument("--view-thresh", type=float, default=0.6,
                    help="how closely a frame must match the usual court view (0-1)")
    ap.add_argument("--av-offset", type=float, default=0.0,
                    help="seconds to add if the audio is out of sync with the picture")
    # tuning
    ap.add_argument("--start-window", type=float, default=4.0)
    ap.add_argument("--manual-window", type=float, default=1.5)
    ap.add_argument("--rally-window", type=float, default=90.0,
                    help="how far (s) a rally may be from where the capped log puts it")
    ap.add_argument("--gap-cap", type=float, default=45.0,
                    help="log breaks between rallies longer than this are treated as annotator pauses")
    ap.add_argument("--gap-sigma", type=float, default=0.45,
                    help="how much a real break may differ from the log's break (log scale)")
    ap.add_argument("--min-rally-gap", type=float, default=6.0,
                    help="shortest believable time from one rally's last shot to the next serve")
    ap.add_argument("--max-missing", type=int, default=2,
                    help="most rallies in a row that may be left out (e.g. not shown on the stream)")
    ap.add_argument("--tempo", type=float, default=0.8,
                    help="real gap / typed gap inside a rally (0.8 = play is 20%% faster than the log)")
    ap.add_argument("--tempo-sigma", type=float, default=0.25,
                    help="how much that ratio may vary from shot to shot (log scale)")
    ap.add_argument("--pause-penalty", type=float, default=3.0,
                    help="most a long break between rallies (timeout, replay) costs")
    ap.add_argument("--skip-penalty", type=float, default=1.0)
    ap.add_argument("--min-db", type=float, default=8.0)
    ap.add_argument("--band", type=float, nargs=2, default=[1000, 6000])
    ap.add_argument("--min-match-frac", type=float, default=0.6)
    ap.add_argument("--hit-model", help="hit classifier from train_hit_model.py: score pops with "
                    "it instead of by loudness (uses pose/<game>.npz if present)")
    ap.add_argument("--serve-onsets", help="npy of YouTube-second times where players start moving after standing still")
    ap.add_argument("--sw-before", type=float, default=2.4)
    ap.add_argument("--sw-after", type=float, default=0.1)
    ap.add_argument("--min-pop-score", type=float, default=1.5,
                    help="pops scoring below this (3 = a typical hit) are not trusted for a shot's time")
    args = ap.parse_args()
    global SERVE_WIN
    if args.serve_onsets:
        SERVE_WIN = np.load(args.serve_onsets) - (args.file_start or 0.0)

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
    if (args.first_serve is not None or args.game_end is not None) and len(gids) > 1:
        sys.exit("--first-serve/--game-end apply to one game; run games one at a time or fill first_serve_sec in games.csv.")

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
        seg1 = min(dur, s_hi + span * 1.1 + 300) if args.game_end is None else             min(dur, args.game_end - file_start + 30)
        print(f"  Reading audio {seg0 / 60:.1f}-{seg1 / 60:.1f} min ...")
        y = extract_audio(video, seg0, seg1 - seg0)
        pt, ps = detect_pops(y, tuple(args.band), args.min_db)
        pt = pt + seg0
        print(f"  {len(pt)} pop candidates")
        mv = None if args.no_view_check else main_view(video, seg0, seg1 - seg0, thresh=args.view_thresh)

        def wide_at(t):
            vt, vok, _ = mv
            return vok[np.clip(np.searchsorted(vt, np.asarray(t, float)) - 1, 0, len(vt) - 1)]

        if mv is not None:
            print(f"  Wide court view {mv[1].mean():.0%} of the time")
            if args.drop_offview_pops:
                keep = wide_at(pt)
                print(f"  Dropped {(~keep).sum()} pops heard while the wide view was off screen")
                pt, ps = pt[keep], ps[keep]
        if len(pt) < 10:
            print("  Too few pops found; is there audio? Skipping.")
            continue

        if args.game_end is not None:
            game_end, end_known = args.game_end - file_start, True
        elif len(gids) == 1 and file_start > 0:          # a clip cut to this one game
            game_end, end_known = dur, True
        else:
            game_end, end_known = dur, False

        manual = {}
        for ix, row in g.iterrows():
            if row.align_method in HAND and num(row.contact_sec) is not None:
                manual[ix] = float(row.contact_sec) - file_start - args.av_offset

        rewards = None
        if args.hit_model:
            import hit_features as HF
            print("  Scoring pops with the hit model ...")
            prob = HF.hit_probability(args.hit_model, video, file_start, pt + file_start, gid,
                                      y=y, seg0=seg0, view=mv)
            rewards = 3.6 * prob                        # p = 0.83 scores like a typical loud hit
            print(f"  {int((prob >= 0.5).sum())} pops look like hits (p >= 0.5)")

        print("  Placing rallies ...")
        t_local, meth, report = align_game(g, pt, ps, s_lo, s_hi, None if auto else start,
                                           game_end, end_known, args, manual, rewards=rewards)
        hand = [ix for ix in manual]                     # keep "tap" / "frame" labels as they were
        meth[hand] = g.loc[hand, "align_method"].to_numpy()
        if auto and t_local.notna().any():
            start = float(t_local.dropna().iloc[0])
            print(f"  Best guess for first serve: {start + file_start:.2f} s in the YouTube video "
                  f"({(start + file_start) / 60:.1f} min). Check it!")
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
        if mv is not None and ok.any():
            # pose features need the usual wide camera: mark contacts seen from elsewhere
            wide = wide_at(t_local[ok].to_numpy())
            us = shots.loc[g.index[ok], "usable"]
            fill = us.map(blank) | us.astype(str).isin(["True", "False", "1", "0", "1.0", "0.0"])
            shots.loc[g.index[ok][fill.to_numpy()], "usable"] = np.where(wide, "1", "0")[fill.to_numpy()]
            print(f"  {int((~wide).sum())} contacts happen off the wide view (usable=0)")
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