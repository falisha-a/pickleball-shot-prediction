"""Run pose + tracking in a window around each logged shot, using the alignment team's timestamps.

Usage:
    python scripts/run_shot_pose.py --game G4 G6 --dry-run     # just build the shot manifest, no video
    python scripts/run_shot_pose.py --game G4 G6 --sample 20   # ~20 evenly spaced shots per game
    python scripts/run_shot_pose.py --game G6 --sample 0 --video M2.mp4   # every eligible shot, local video

READS (never modifies) pkl/:
    shots.csv            shot_id, rally_nbr, shot_nbr, player_id, shot_type, contact_sec, align_method
    games.csv            game_id -> youtube_id (and local_file / file_start_sec if the team has the mp4)
    labels/<game>_taps.csv   hand-labelled contact times (method frame/tap/skip) from tap_label.py
    features/<game>.csv      audio pops with a wide_view flag (1 = usual wide camera, 0 = replay/side view)

TIME: contact_sec is seconds in the ORIGINAL YOUTUBE VIDEO (not seconds into a clip).
A local file starting at YouTube time F (games.csv file_start_sec) has frame i at t = F + i/fps.

WHICH TIME IS TRUSTED (checked against the video, see the notes in the PR/summary):
  1. labels/<game>_taps.csv (human-labelled contact frame)    -> source "tap_label"
  2. shots.csv contact_sec, only if the game has no hand labels OR the rally is confirmed
     by a hand label within --csv-tol seconds. In G6 the csv times from rally 4 on sit ~8 min
     away from the hand labels (verified on the scoreboard), so unlabelled G6 rallies are dropped.

DROP REASONS (before any pose work):
    annotator skipped (contact not visible)    tap_label.py 'skip'
    no contact time                            neither a label nor a shots.csv time
    shots.csv time unverified                  csv time in a game whose hand labels disagree with it
    interpolated time                          shots.csv align_method 'interp' (no audio match)
    not wide view                              features wide_view == 0 near the contact (replay/side cam)
    video unavailable                          could not download / read the window
FAR-COURT CROP: a second detection pass on the far half of the court, upscaled ~1.9x, is merged with the
    full-frame pass before tracking (see FAR_CROP). ~1.9x the pose cost; far players found in 98% vs 72% of frames.
    Tuned for the fixed M2 camera; use --no-far-crop for other views.

RALLY PARITY (default; --no-rally-parity turns it off): consecutive shots always alternate sides, so a rally's hitter sides are one binary
    choice. Per-shot side evidence (near vs far best swing) is pooled over the rally to pick it, and the hitter is
    then the stronger swinger of that side's two players. Needs numbered shots without gaps/duplicates in the log.
    A rally with fewer than --parity-min-shots measured shots keeps the per-shot gate instead (nothing to pool).

CAMERA CUTS: each span is scanned for hard cuts (frame-difference > --cut-thresh). A shot's window is trimmed
    to the cut-free stretch around its contact and the tracker restarts at every cut. A shot is dropped if
    less than --min-pre s of footage precedes contact in that stretch ("camera cut before contact").
HITTER GATE (replaces the old "4 players tracked" gate; shots.csv has no hitter/side info for G4/G6):
    candidates = persistent court-area person tracks (feet inside COURT_POLY, >= --min-person-px tall,
    mean conf >= --min-track-conf, present in >= --persist of the frames around contact).
    swing score = peak wrist speed (body-heights per second) in [contact-0.2 s, contact+0.1 s].
    hitter = highest score. Dropped if no candidate, no measurable swing, swing < --min-swing, or
    the best swing is < --min-margin x the runner-up ("ambiguous"), or a persistent candidate's wrists
    could not be measured (it might be the real hitter, e.g. a server cut off by the frame edge) unless
    --allow-unmeasured. Candidates must be tracked for >= --persist of the WHOLE window, which rejects
    shadows (person-shaped, but only tracked for part of it).
    CAVEAT: if the real hitter is not detected, a different player can win, so a passing shot is not
    guaranteed to have the right hitter. The overlays highlight the chosen hitter so you can check.
    n_players (persistent court players) is still recorded as context.

PER-GAME OUTPUT in --out-dir/<game>/:
    shots_manifest.csv   every shot in the game: contact_sec, ts_source, status, reason, segment, window used,
                         n_frames, n_players, hitter_track_id, hitter_side, hitter_swing, hitter_margin
    pose.npz             one row per detection: t (YouTube s), span_id (= segment), track_id, box (4), box_conf,
                         kpts (17, 3). Track ids are only valid WITHIN a span_id (tracker restarts per span).
    overlays/<shot_id>.mp4   skeleton overlay of the shot window: hitter in green, CONTACT flash
    summary.json
Downloaded clips are cached in data/shots/<game>/ (git-ignored).
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import get_game as GG  # noqa: E402
import run_pose as RP  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
DEFAULT_FPS = 29.97
# Court area (court + ~80 px margin for players outside the lines) in normalised x/W, y/H, for the fixed
# near-court broadcast view used in M2 (G4/G6). Drawn from the G4 serve frame; stands/ref seating fall outside.
# Different venue/camera => pass --no-court-filter or a new polygon.
# Far-court region (normalised x0, y0, x1, y1) for the second, upscaled detection pass. Far players are ~120 px
# tall in 1080p, near the model's limit; upscaling the crop ~1.9x raised "both far players found" from 72% to
# 98% of frames on 120 G4/G6 frames. Camera-specific (M2 view); disable with --no-far-crop.
FAR_CROP = (500 / 1920, 40 / 1080, 1500 / 1920, 400 / 1080)
NET_Y = 0.33   # feet below this fraction of frame height = near side of the net, above = far side
WRISTS = (9, 10)  # COCO left/right wrist
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
            (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6)]
COURT_FT = (20.0, 44.0)     # pickleball court: width, length (feet)
CORNERS = None              # the video's 4 marked court corners (normalised), when cameras.json has them
COURT_POLY = np.array([[0.320, 0.118], [0.6875, 0.118], [0.986, 1.0], [0.0, 1.0], [0.0, 0.88]], np.float32)


# --------------------------------------------------------------------------- per-video camera geometry
# COURT_POLY, NET_Y and FAR_CROP above are the M2 defaults. Every video has its own camera, so process_game()
# calls use_camera() which overwrites these three module globals from configs/cameras.json (keyed by YouTube id).
CAMERA_CONFIG = REPO / "configs" / "cameras.json"


COURT_GATE_FT = (-6.0, 26.0, -10.0, 54.0)     # x0, x1, y0, y1: where a player's feet can be, in court feet


def _court_h(corners):
    court = np.array([[0, 0], [COURT_FT[0], 0], [COURT_FT[0], COURT_FT[1]], [0, COURT_FT[1]]], np.float32)
    return cv2.getPerspectiveTransform(np.array(corners, np.float32), court)


def image_to_court(corners, pts):
    """Normalised image points -> court feet (x 0..20 across, y 0 far baseline .. 44 near baseline)."""
    return cv2.perspectiveTransform(np.array(pts, np.float32).reshape(-1, 1, 2), _court_h(corners))[:, 0]


def court_to_image(corners, pts):
    return cv2.perspectiveTransform(np.array(pts, np.float32).reshape(-1, 1, 2), np.linalg.inv(_court_h(corners)))[:, 0]


def camera_from_corners(corners, margin_x=0.30, margin_y=0.12, to_bottom=True):
    """Derive (court polygon, net_y, far_crop) from 4 court corners (normalised; far-left, far-right, near-right,
    near-left). net_y = where the two diagonals cross (the net sits at the middle of the court). The polygon is the
    court grown about its centre (people stand outside the lines) and clipped to the frame; the far crop is the
    far half (far baseline to just below the net) with a side margin."""
    c = np.array(corners, np.float64)
    (x1, y1), (x2, y2), (x3, y3), (x4, y4) = c
    # intersection of the diagonals far-left--near-right and far-right--near-left (standard two-line formula)
    den = (x1 - x3) * (y2 - y4) - (y1 - y3) * (x2 - x4)
    if abs(den) < 1e-9:
        raise ValueError("court corners are degenerate")
    net_y = ((x1 * y3 - y1 * x3) * (y2 - y4) - (y1 - y3) * (x2 * y4 - y2 * x4)) / den
    ctr = c.mean(0)
    poly = ctr + (c - ctr) * np.array([1 + margin_x, 1 + margin_y])
    if to_bottom:
        poly[2:, 1] = 1.0                                       # near edge: players run past the near baseline, to the frame bottom
    poly = np.clip(poly, 0, 1)
    # far crop = bounding box of the far half (far baseline to the net), found in court coordinates so it also works when
    # the camera looks from a corner; extra room above for the far players' heads
    net_pts = court_to_image(corners, [[0, COURT_FT[1] / 2], [COURT_FT[0], COURT_FT[1] / 2]])
    half = np.vstack([c[:2], net_pts])
    fc = (max(half[:, 0].min() - 0.06, 0), max(c[:2, 1].min() - 0.12, 0), min(half[:, 0].max() + 0.06, 1), min(half[:, 1].max() + 0.04, 1))
    return poly.astype(np.float32), float(net_y), fc


def use_camera(yt_id, cfg_path=None):
    """Set COURT_POLY / NET_Y / FAR_CROP for this video from configs/cameras.json. Returns a description, or None
    when the video has no entry (the caller should stop and ask for `scripts/mark_court.py`)."""
    global COURT_POLY, NET_Y, FAR_CROP, CORNERS
    cfg = json.loads(Path(cfg_path or CAMERA_CONFIG).read_text()) if Path(cfg_path or CAMERA_CONFIG).exists() else {}
    e = cfg.get(str(yt_id))
    if not e:
        return None
    if "corners" in e:
        poly, net, fc = camera_from_corners(e["corners"], *e.get("margin", [0.30, 0.12]), to_bottom=e.get("to_bottom", True))
        how = "derived from 4 marked corners"
    else:
        poly, net, fc = np.array(e["poly"], np.float32), float(e["net_y"]), tuple(e["far_crop"])
        how = "explicit values"
    if "poly" in e and "corners" in e:                          # explicit values win over derived ones
        poly = np.array(e["poly"], np.float32)
    COURT_POLY, NET_Y, FAR_CROP = poly, net, tuple(fc)
    CORNERS = e.get("corners")
    return f"camera {yt_id} ({how}): net_y={NET_Y:.3f}, far_crop={tuple(round(v, 3) for v in FAR_CROP)}"


# --------------------------------------------------------------------------- manifest
def read_opt(path: Path):
    return pd.read_csv(path, low_memory=False) if path.exists() else None


HAND_METHODS = ("frame", "tap", "tap_nosnap")      # tap_label.py: stepped frame, snapped tap, tap with no sound


def build_manifest(game: str, pkl: Path, pre: float, post: float, csv_tol: float = 1.0,
                   wide_tol: float = 0.3) -> pd.DataFrame:
    shots = pd.read_csv(pkl / "shots.csv", low_memory=False)
    S = shots[shots.game_id == game]
    if S.empty:
        sys.exit(f"{game} not in {pkl / 'shots.csv'}")
    taps = read_opt(pkl / "labels" / f"{game}_taps.csv")
    feats = read_opt(pkl / "features" / f"{game}.csv")

    M = S[["shot_id", "rally_nbr", "shot_nbr", "player_id", "shot_type"]].copy().reset_index(drop=True)
    csv_t = S.set_index("shot_id").contact_sec
    csv_m = S.set_index("shot_id").align_method
    tap = taps.set_index("shot_id") if taps is not None else None

    # rallies whose csv times are confirmed by a hand label within csv_tol seconds
    confirmed = set()
    if taps is not None:
        t = taps[taps.method.isin(HAND_METHODS) & taps.contact_sec.notna()]
        t = t.merge(csv_t.rename("csv_t"), left_on="shot_id", right_index=True)
        confirmed = set(t[(t.csv_t.notna()) & ((t.contact_sec - t.csv_t).abs() <= csv_tol)].rally_nbr)

    contact, source, reason = [], [], []
    for _, r in M.iterrows():
        sid, c, src, why = r.shot_id, np.nan, "", ""
        if tap is not None and sid in tap.index:
            m = tap.loc[sid]
            if m.method not in HAND_METHODS or pd.isna(m.contact_sec):
                why = "annotator skipped (contact not visible)"
            else:
                c, src = float(m.contact_sec), "tap_label"
        else:
            v = csv_t.get(sid)
            if pd.isna(v):
                why = "no contact time"
            elif taps is not None and r.rally_nbr not in confirmed:
                why = "shots.csv time unverified (disagrees with hand labels in this game)"
            elif csv_m.get(sid) == "interp":
                why = "interpolated time (no audio match)"
            else:
                c, src = float(v), f"shots.csv:{csv_m.get(sid)}"
        contact.append(c); source.append(src); reason.append(why)
    M["contact_sec"], M["ts_source"], M["reason"] = contact, source, reason

    # camera check from the audio-feature table's wide_view flag
    if feats is not None and "wide_view" in feats:
        ft, wv = feats.t.values, feats.wide_view.values
        for i in M.index[M.reason == ""]:
            j = np.abs(ft - M.at[i, "contact_sec"]).argmin()
            if abs(ft[j] - M.at[i, "contact_sec"]) <= wide_tol and wv[j] == 0:
                M.at[i, "reason"] = "not wide view (replay/side camera)"

    M["win_start"] = M.contact_sec - pre
    M["win_end"] = M.contact_sec + post
    M["status"] = np.where(M.reason == "", "eligible", "dropped")
    M["span_id"] = -1
    M["n_frames"] = np.nan
    M["n_players"] = np.nan
    return M


def pick_sample(M: pd.DataFrame, n: int, rallies=None, rally_shots: int = 0, min_rally: int = 6) -> pd.Series:
    """Boolean mask of eligible shots to process: all if n == 0, else n evenly spaced in time order.
    With `rallies`, every eligible shot of those rally numbers instead. With `rally_shots`, whole rallies
    (with >= min_rally eligible shots, so rally parity has enough to pool) evenly spaced through the game until
    about that many shots are selected."""
    el = M[M.status == "eligible"].sort_values("contact_sec")
    if rallies:
        return M.index.isin(el[el.rally_nbr.isin(rallies)].index)
    if rally_shots:
        cnt = el.groupby("rally_nbr").size(); cnt = cnt[cnt >= min_rally]
        if cnt.sum() <= rally_shots:
            pick = cnt.index
        else:
            k = int(np.ceil(rally_shots / cnt.mean()))
            pick = cnt.index[np.unique(np.linspace(0, len(cnt) - 1, k).round().astype(int))]
        return M.index.isin(el[el.rally_nbr.isin(pick)].index)
    if n <= 0 or len(el) <= n:
        keep = el.index
    else:
        keep = el.index[np.unique(np.linspace(0, len(el) - 1, n).round().astype(int))]
    return M.index.isin(keep)


def build_spans(M: pd.DataFrame, mask) -> list[dict]:
    """Merge overlapping windows within a rally into spans (one tracker run each)."""
    spans = []
    for _, g in M[mask].sort_values(["rally_nbr", "contact_sec"]).groupby("rally_nbr", sort=False):
        cur = None
        for i, r in g.iterrows():
            if cur and r.win_start <= cur["t1"]:
                cur["t1"] = max(cur["t1"], r.win_end); cur["idx"].append(i)
            else:
                cur = {"t0": r.win_start, "t1": r.win_end, "idx": [i]}
                spans.append(cur)
    spans.sort(key=lambda s: s["t0"])
    for k, s in enumerate(spans):
        s["id"] = k
        for i in s["idx"]:
            M.at[i, "span_id"] = k
    return spans


def reason_counts(M: pd.DataFrame, status: str) -> dict:
    return M[M.status == status].reason.value_counts().to_dict()


# --------------------------------------------------------------------------- video helpers
def clip_seconds(path) -> float:
    cap = cv2.VideoCapture(str(path))
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS
    cap.release()
    return n / fps


def frame_step(fps):
    """Frames to advance per processed frame: 60 fps video is read at every other frame, matching the 30 fps games."""
    return max(1, int(round(fps / DEFAULT_FPS)))


def open_source(path, src_start, seek, fps_hint=DEFAULT_FPS):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or fps_hint
    wh = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    return cap, fps / frame_step(fps), wh          # the fps of the frames iter_frames yields


def iter_frames(path, src_start, seek, t0, t1, fps_hint=DEFAULT_FPS):
    """Yield (t_youtube_s, frame) for frames with t0 <= t <= t1."""
    cap, _, _ = open_source(path, src_start, seek, fps_hint)
    fps = cap.get(cv2.CAP_PROP_FPS) or fps_hint                     # native rate: index <-> time
    step = frame_step(fps)
    i0 = max(0, int(round((t0 - src_start) * fps)))
    i1 = int(round((t1 - src_start) * fps))
    if seek:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    idx = i0 if seek else 0
    while idx <= i1:
        ok, frame = cap.read()
        if not ok:
            break
        if idx >= i0 and idx % step == 0:
            yield src_start + idx / fps, frame
        idx += 1
    cap.release()


def scan_span(path, src_start, seek, t0, t1, thresh):
    """Cheap pre-pass: (cut_times, frame_times, fps, (W,H)). A cut time = first frame of the new shot."""
    _, fps, wh = open_source(path, src_start, seek)
    cuts, times, prev = [], [], None
    for t, f in iter_frames(path, src_start, seek, t0 - 0.1, t1 + 0.1):
        g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.float32)
        if prev is not None and np.abs(g - prev).mean() > thresh:
            cuts.append(t)
        prev = g
        if t0 - 1e-6 <= t <= t1 + 1e-6:
            times.append(t)
    return cuts, times, fps, wh


# --------------------------------------------------------------------------- pose
def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def detect_with_far_crop(model, frame, device, conf, imgsz):
    """Full-frame detection + upscaled far-court crop detection, merged by NMS (higher conf wins)."""
    H, W = frame.shape[:2]
    r = model.predict(frame, device=device, conf=conf, imgsz=imgsz, verbose=False)[0]
    B, C, K = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.keypoints.data.cpu().numpy()
    n_full = len(C)
    x0, y0, x1, y1 = int(FAR_CROP[0] * W), int(FAR_CROP[1] * H), int(FAR_CROP[2] * W), int(FAR_CROP[3] * H)
    sc = imgsz / (x1 - x0)
    up = cv2.resize(frame[y0:y1, x0:x1], None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
    r2 = model.predict(up, device=device, conf=conf, imgsz=imgsz, verbose=False)[0]
    if len(r2.boxes):
        b2, c2, k2 = r2.boxes.xyxy.cpu().numpy() / sc, r2.boxes.conf.cpu().numpy(), r2.keypoints.data.cpu().numpy().copy()
        k2[:, :, :2] /= sc
        # keep only people fully inside the crop (a person cut by the crop edge gets a clipped box)
        inside = (b2[:, 0] > 4) & (b2[:, 1] > 4) & (b2[:, 2] < (x1 - x0) - 4) & (b2[:, 3] < (y1 - y0) - 4)
        b2, c2, k2 = b2[inside], c2[inside], k2[inside]
        b2 = b2 + np.array([x0, y0, x0, y0])
        k2[:, :, :2] += np.array([x0, y0])
        B, C, K = np.concatenate([B, b2]), np.concatenate([C, c2]), np.concatenate([K, k2])
    # Crop detections win over full-frame ones for the same person: a far player's keypoints then come from
    # the same (higher-resolution) pass every frame instead of alternating between two slightly different fits,
    # which would show up as fake wrist motion.
    order = np.concatenate([np.argsort(-C[n_full:]) + n_full, np.argsort(-C[:n_full])])
    keep = []
    for i in order:
        if all(_iou(B[i], B[j]) <= 0.4 for j in keep):
            keep.append(i)
    keep = np.array(keep, dtype=int)
    return B[keep], C[keep], K[keep]


def make_tracker():
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml
    return BYTETracker(IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml"))))


def run_segment(model_path, device, path, src_start, seek, t0, t1, imgsz, conf, far_crop=True):
    """Track people over [t0, t1] with a fresh tracker. Returns list of (t, ids, boxes, confs, kpts)."""
    from ultralytics import YOLO
    from ultralytics.engine.results import Boxes
    model = YOLO(model_path)  # fresh model => fresh ByteTrack state (ids restart at 1)
    tracker = make_tracker() if far_crop else None
    rows = []
    for t, frame in iter_frames(path, src_start, seek, t0, t1):
        if not far_crop:
            r = model.track(frame, persist=True, tracker="bytetrack.yaml", device=device,
                            conf=conf, imgsz=imgsz, verbose=False)[0]
            b = r.boxes
            if len(b):
                tid = b.id.int().cpu().numpy() if b.id is not None else np.full(len(b), -1)
                rows.append((t, tid, b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), r.keypoints.data.cpu().numpy()))
            continue
        B, C, K = detect_with_far_crop(model, frame, device, conf, imgsz)
        det = Boxes(np.c_[B, C, np.zeros(len(C))].astype(np.float32).reshape(-1, 6), frame.shape[:2])
        tr = tracker.update(det, frame)
        if len(tr):
            idx = tr[:, -1].astype(int)
            rows.append((t, tr[:, 4].astype(int), tr[:, :4], tr[:, 5], K[idx]))
    return rows


_FULL_CACHE = {}


def segment_from_full_pose(pose_dir, t0, t1):
    """Same rows as run_segment, but read from a whole-video pose run (scripts/run_full_pose.py) instead of re-running
    pose: one continuous tracker for the whole video, so a player keeps one track id across shots."""
    pose_dir = Path(pose_dir)
    meta = json.loads((pose_dir / "meta.json").read_text())
    fpc, fps = int(meta["frames_per_chunk"]), float(meta["fps"])
    f0, f1 = max(0, int(np.floor(t0 * fps)) - 1), int(np.ceil(t1 * fps)) + 1
    rows = []
    for k in range(f0 // fpc, f1 // fpc + 1):
        f = pose_dir / f"chunk_{k:04d}.npz"
        if not f.exists():
            raise FileNotFoundError(f"{f} missing: full pose does not cover t={t0:.1f}-{t1:.1f}s")
        if k not in _FULL_CACHE:
            if len(_FULL_CACHE) >= 3:
                _FULL_CACHE.pop(next(iter(_FULL_CACHE)))
            z = np.load(f)
            _FULL_CACHE[k] = {n: z[n] for n in ("t", "track_id", "box", "box_conf", "kpts")}
        z = _FULL_CACHE[k]
        m = (z["t"] >= t0 - 1e-6) & (z["t"] <= t1 + 1e-6)
        for t in np.unique(z["t"][m]):
            j = np.flatnonzero(m & (z["t"] == t))
            rows.append((float(t), z["track_id"][j], z["box"][j], z["box_conf"][j], z["kpts"][j]))
    return rows


def wrist_swing(tt, box, kp, contact, fps, rel=True):
    """Peak arm-swing speed (body-heights/s) in [contact-0.2, contact+0.1]; nan if not measurable.

    rel=True measures each wrist relative to its own-side shoulder, so running/lunging (whole-body motion)
    doesn't count as a swing; positions get a 3-frame centred mean first to damp keypoint jitter.
    """
    h = float(np.median(box[:, 3] - box[:, 1]))
    best = np.nan
    for w, sh in zip(WRISTS, (5, 6)):
        ok_kp = (kp[:, w, 2] >= 0.3) & ((kp[:, sh, 2] >= 0.3) if rel else True)
        p = kp[:, w, :2].copy()
        if rel:
            p = p - kp[:, sh, :2]
        p[~ok_kp] = np.nan
        p = pd.DataFrame(p).rolling(3, center=True, min_periods=2).mean().to_numpy()
        dt = np.diff(tt)
        v = np.linalg.norm(np.diff(p, axis=0), axis=1) / np.where(dt > 0, dt, np.nan) / h
        v[dt >= 2.5 / fps] = np.nan
        tm = (tt[1:] + tt[:-1]) / 2
        zone = (tm >= contact - 0.2) & (tm <= contact + 0.1) & np.isfinite(v)
        if zone.sum() >= 3:
            best = np.nanmax([best, v[zone].max()]) if np.isfinite(best) else v[zone].max()
    return best


def judge_shot(M, i, det, ftimes, wh, fps, a):
    """Fill window/frames/n_players/hitter columns for shot i from detections `det` of its segment."""
    lo, hi, c = M.at[i, "win_start_used"], M.at[i, "win_end_used"], M.at[i, "contact_sec"]
    fr = np.array([t for t in ftimes if lo - 1e-6 <= t <= hi + 1e-6])
    M.at[i, "n_frames"] = len(fr)
    expected = int(round((M.at[i, "win_end"] - M.at[i, "win_start"]) * fps))
    if c - lo < a.min_pre or hi - c < a.min_post:
        M.at[i, "status"], M.at[i, "reason"] = "dropped", \
            f"camera cut at contact (only {max(c - lo, 0):.2f}s of cut-free footage before, {max(hi - c, 0):.2f}s after)"
        return
    if len(fr) < 0.9 * (hi - lo) * fps:
        M.at[i, "status"], M.at[i, "reason"] = "dropped", f"video unavailable ({len(fr)} frames decoded)"
        return
    poly = (COURT_POLY * np.array(wh, np.float32)).astype(np.float32)
    zlo, zhi = max(lo, c - 0.5), min(hi, c + 0.1)
    zframes = max(1, int(((fr >= zlo - 1e-6) & (fr <= zhi + 1e-6)).sum()))
    w = (det["t"] >= lo - 1e-6) & (det["t"] <= hi + 1e-6)
    z = (det["t"] >= zlo - 1e-6) & (det["t"] <= zhi + 1e-6)
    n_players, cands = 0, []
    for k in np.unique(det["track_id"][w]):
        if k < 0:
            continue
        mk, mz = w & (det["track_id"] == k), z & (det["track_id"] == k)
        bx = det["box"][mk]
        if np.median(bx[:, 3] - bx[:, 1]) < a.min_person_px:
            continue
        feet = (float(np.median((bx[:, 0] + bx[:, 2]) / 2)), float(np.median(bx[:, 3])))
        if CORNERS is not None:                       # marked court: gate and side in court feet (any camera angle)
            fx, fy = image_to_court(CORNERS, [[feet[0] / wh[0], feet[1] / wh[1]]])[0]
            x0, x1, y0, y1 = COURT_GATE_FT
            inside, near = x0 <= fx <= x1 and y0 <= fy <= y1, fy > COURT_FT[1] / 2
        else:                                         # M2: hand-tuned polygon and horizontal net line
            inside, near = cv2.pointPolygonTest(poly, feet, False) >= 0, feet[1] / wh[1] > NET_Y
        if not a.no_court_filter and not inside:
            continue
        if mk.sum() >= a.persist * len(fr) and det["box_conf"][mk].mean() >= 0.5:
            n_players += 1
        # whole-window persistence (not just around contact): rejects shadows, which are person-shaped
        # but only tracked for a fraction of the window
        if mk.sum() >= a.persist * len(fr) and mz.sum() >= a.persist * zframes \
                and det["box_conf"][mk].mean() >= a.min_track_conf:
            o = np.argsort(det["t"][mk])
            sc = wrist_swing(det["t"][mk][o], bx[o], det["kpts"][mk][o], c, fps, rel=not a.abs_wrist)
            cands.append((k, sc, "near" if near else "far"))
    M.at[i, "n_players"] = n_players
    scored = sorted([x for x in cands if np.isfinite(x[1])], key=lambda x: -x[1])
    M.at[i, "n_unmeasured"] = len(cands) - len(scored)
    for side in ("near", "far"):   # evidence for the rally-level side inference
        ss = [x for x in scored if x[2] == side]
        M.at[i, f"{side}_track"] = ss[0][0] if ss else np.nan
        M.at[i, f"{side}_swing"] = round(ss[0][1], 2) if ss else np.nan
        M.at[i, f"{side}_margin"] = (round(ss[0][1] / ss[1][1], 2) if len(ss) > 1 and ss[1][1] > 0 else (99.0 if ss else np.nan))
    if not cands:
        M.at[i, "status"], M.at[i, "reason"] = "dropped", "hitter not found (no court player tracked around contact)"
        return
    if not scored:
        M.at[i, "status"], M.at[i, "reason"] = "dropped", "hitter not found (wrists not measurable)"
        return
    best = scored[0]
    margin = best[1] / scored[1][1] if len(scored) > 1 and scored[1][1] > 0 else np.inf
    M.at[i, "hitter_track_id"], M.at[i, "hitter_side"] = best[0], best[2]
    M.at[i, "hitter_swing"], M.at[i, "hitter_margin"] = round(best[1], 2), round(margin, 2) if np.isfinite(margin) else 99.0
    if len(cands) > len(scored) and not a.allow_unmeasured:
        M.at[i, "status"], M.at[i, "reason"] = "dropped", \
            "hitter uncertain (a tracked player's wrists were not measurable, e.g. cut off by the frame edge)"
    elif best[1] < a.min_swing:
        M.at[i, "status"], M.at[i, "reason"] = "dropped", f"hitter not found (no clear swing, peak {best[1]:.1f} < {a.min_swing})"
    elif margin < a.min_margin:
        M.at[i, "status"], M.at[i, "reason"] = "dropped", f"hitter ambiguous (best/runner-up swing {margin:.2f} < {a.min_margin})"
    else:
        M.at[i, "status"] = "ok"


def add_court_positions(M, det, wh_of):
    """For each kept shot: the hitter's feet at contact, in pixels and in court feet. Court frame: x = 0..20 from the
    far-left sideline as seen on screen, y = 0 (far baseline) .. 44 (near baseline), net at y = 22. Feet = midpoint
    of the two ankles when both are confident, else the bottom centre of the box; median over contact +/- 0.1 s."""
    for c in ("hitter_feet_x_px", "hitter_feet_y_px", "hitter_court_x_ft", "hitter_court_y_ft"):
        M[c] = np.nan
    M["feet_source"] = ""
    if CORNERS is None:
        return
    court = np.array([[0, 0], [COURT_FT[0], 0], [COURT_FT[0], COURT_FT[1]], [0, COURT_FT[1]]], np.float32)
    for i in M.index[M.status == "ok"]:
        key = int(M.at[i, "span_id"])
        m = (det["span_id"] == key) & (det["track_id"] == int(M.at[i, "hitter_track_id"])) \
            & (np.abs(det["t"] - M.at[i, "contact_sec"]) <= 0.1)
        if not m.any():
            continue
        pts, ankles = [], 0
        for box, kp in zip(det["box"][m], det["kpts"][m]):
            if (kp[15:17, 2] >= 0.3).all():
                pts.append(kp[15:17, :2].mean(0)); ankles += 1
            else:
                pts.append([(box[0] + box[2]) / 2, box[3]])
        px = np.median(np.array(pts, np.float64), axis=0)
        H = cv2.getPerspectiveTransform((np.array(CORNERS) * np.array(wh_of[key])).astype(np.float32), court)
        ft = cv2.perspectiveTransform(px.reshape(1, 1, 2).astype(np.float32), H)[0, 0]
        M.at[i, "hitter_feet_x_px"], M.at[i, "hitter_feet_y_px"] = round(float(px[0]), 1), round(float(px[1]), 1)
        M.at[i, "hitter_court_x_ft"], M.at[i, "hitter_court_y_ft"] = round(float(ft[0]), 2), round(float(ft[1]), 2)
        M.at[i, "feet_source"] = "ankles" if ankles * 2 >= len(pts) else "box bottom"


def apply_rally_parity(M, a):
    """Decide each rally's hitter side by parity: shots alternate near/far, so odd shot numbers share one side and
    even ones the other. Pool the evidence from every measured shot in the rally to pick which assignment fits,
    then choose the hitter among the assigned side's two players. Shots are re-judged on that basis."""
    n_rallies = n_amb = 0
    for r, g in M[M.selected].groupby("rally_nbr"):
        g = g[g.status.isin(["ok", "dropped"]) & (g.near_swing.notna() | g.far_swing.notna())
              & ~g.reason.fillna("").str.contains("camera cut|video unavailable")]
        if g.empty:
            continue
        ns, fs = g.near_swing.fillna(0).to_numpy(), g.far_swing.fillna(0).to_numpy()
        e = (ns - fs) / (ns + fs + 1e-6)                       # >0: the near side swung harder
        sign = np.where(g.shot_nbr.to_numpy() % 2 == 1, 1.0, -1.0)
        score = float((sign * e).sum())                        # >0: odd shots near / even shots far
        conf = abs(score) / len(g)
        n_rallies += 1
        odd_near = score > 0
        if len(g) < a.parity_min_shots:                        # too few shots to pool: keep the per-shot judgment
            continue
        ambiguous = conf < a.parity_min_conf
        n_amb += ambiguous
        for i in M.index[(M.rally_nbr == r) & M.selected]:
            if M.at[i, "status"] not in ("ok", "dropped") or "camera cut" in str(M.at[i, "reason"]) \
                    or "video unavailable" in str(M.at[i, "reason"]):
                continue
            side = "near" if (M.at[i, "shot_nbr"] % 2 == 1) == odd_near else "far"
            M.at[i, "rally_parity_conf"], M.at[i, "side_source"] = round(conf, 2), "rally parity"
            M.at[i, "hitter_side"] = side
            M.at[i, "hitter_track_id"], M.at[i, "hitter_swing"], M.at[i, "hitter_margin"] = \
                M.at[i, f"{side}_track"], M.at[i, f"{side}_swing"], M.at[i, f"{side}_margin"]
            if ambiguous:
                M.at[i, "status"], M.at[i, "reason"] = "dropped", \
                    f"rally side ambiguous (only {len(g)} measured shots, agreement {conf:.2f})"
            elif pd.isna(M.at[i, "hitter_swing"]):
                M.at[i, "status"], M.at[i, "reason"] = "dropped", f"hitter not found (no measurable {side}-side player)"
            elif M.at[i, "hitter_swing"] < a.min_swing_parity:
                M.at[i, "status"], M.at[i, "reason"] = "dropped", \
                    f"hitter not found (no clear swing on the {side} side, peak {M.at[i, 'hitter_swing']:.1f})"
            elif M.at[i, "hitter_margin"] < a.min_margin:
                M.at[i, "status"], M.at[i, "reason"] = "dropped", \
                    f"hitter ambiguous (teammates' swings within {M.at[i, 'hitter_margin']:.2f}x)"
            else:
                M.at[i, "status"], M.at[i, "reason"] = "ok", ""
    return n_rallies, n_amb


def apply_known_sides(M, a, sides):
    """Hitter side given per shot (a verified near/far label, e.g. pkl/verified/G35_shots.csv) instead of inferred from
    swings. Same hitter choice and the same drop rules as apply_rally_parity, for the given side's players."""
    n = 0
    for i in M.index[M.selected]:
        side = sides.get(str(M.at[i, "shot_id"]))
        if side not in ("near", "far") or M.at[i, "status"] not in ("ok", "dropped") \
                or "camera cut" in str(M.at[i, "reason"]) or "video unavailable" in str(M.at[i, "reason"]) \
                or (pd.isna(M.at[i, "near_swing"]) and pd.isna(M.at[i, "far_swing"]) and M.at[i, "status"] == "dropped"
                    and "not found" in str(M.at[i, "reason"]) and "no court player" in str(M.at[i, "reason"])):
            continue
        M.at[i, "side_source"], M.at[i, "hitter_side"] = "given side", side
        M.at[i, "hitter_track_id"], M.at[i, "hitter_swing"], M.at[i, "hitter_margin"] = \
            M.at[i, f"{side}_track"], M.at[i, f"{side}_swing"], M.at[i, f"{side}_margin"]
        if pd.isna(M.at[i, "hitter_swing"]):
            M.at[i, "status"], M.at[i, "reason"] = "dropped", f"hitter not found (no measurable {side}-side player)"
        elif M.at[i, "hitter_swing"] < a.min_swing_parity:
            M.at[i, "status"], M.at[i, "reason"] = "dropped", \
                f"hitter not found (no clear swing on the {side} side, peak {M.at[i, 'hitter_swing']:.1f})"
        elif M.at[i, "hitter_margin"] < a.min_margin:
            M.at[i, "status"], M.at[i, "reason"] = "dropped", \
                f"hitter ambiguous (teammates' swings within {M.at[i, 'hitter_margin']:.2f}x)"
        else:
            M.at[i, "status"], M.at[i, "reason"] = "ok", ""
        n += 1
    return n


def render_overlay(path, src_start, seek, det, row, wh, out, fps):
    """Draw every tracked person's skeleton for the shot window; hitter in green; CONTACT flash."""
    out.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, wh)
    by_t = {}
    for j in np.where((det["t"] >= row.win_start_used - 1e-6) & (det["t"] <= row.win_end_used + 1e-6))[0]:
        by_t.setdefault(int(round(det["t"][j] * fps)), []).append(j)
    hit = row.hitter_track_id if pd.notna(row.hitter_track_id) else None
    for t, f in iter_frames(path, src_start, seek, row.win_start_used, row.win_end_used):
        for j in by_t.get(int(round(t * fps)), []):
            k = det["track_id"][j]
            is_h = hit is not None and k == hit
            col = (0, 255, 0) if is_h else (200, 120, 0)
            th = 5 if is_h else 2
            x1, y1, x2, y2 = det["box"][j].astype(int)
            cv2.rectangle(f, (x1, y1), (x2, y2), col, th)
            kp = det["kpts"][j]
            for a_, b_ in SKELETON:
                if kp[a_, 2] > 0.3 and kp[b_, 2] > 0.3:
                    cv2.line(f, tuple(kp[a_, :2].astype(int)), tuple(kp[b_, :2].astype(int)), col, th)
            if is_h:
                cv2.putText(f, f"HITTER id{k} {row.hitter_side} swing {row.hitter_swing}", (x1, max(y1 - 12, 30)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 3)
        lab = f"{row.shot_id} {row.shot_type if isinstance(row.shot_type, str) else '-'} [{row.status}] " \
              f"t={t:.2f}s ({t - row.contact_sec:+.2f}s)"
        cv2.putText(f, lab, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        if abs(t - row.contact_sec) <= 0.5 / fps:
            cv2.putText(f, "CONTACT", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 4)
            cv2.rectangle(f, (0, 0), (wh[0] - 1, wh[1] - 1), (0, 0, 255), 12)
        w.write(f)
    w.release()


def process_game(game, a, games_df):
    pkl = Path(a.pkl)
    grow = games_df[games_df.game_id == game]
    yt = str(grow.youtube_id.iloc[0]) if len(grow) else ""
    desc = use_camera(yt, a.camera_config)
    if desc is None:
        print(f"\n=== {game}: SKIPPED - no camera entry for video '{yt}' in {a.camera_config or CAMERA_CONFIG} ===\n"
              f"  mark its 4 court corners once:  python scripts/mark_court.py {game}")
        return {"game": game, "skipped": f"no camera config for video {yt}"}
    print(f"  {desc}")
    out = Path(a.out_dir) / game
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    M = build_manifest(game, pkl, a.pre, a.post, a.csv_tol)
    n_all = len(M)
    pre_drops = reason_counts(M, "dropped")
    n_elig = int((M.status == "eligible").sum())
    mask = pick_sample(M, a.sample, a.rallies, a.rally_shots)
    M["selected"] = mask
    for c_ in ("win_start_used", "win_end_used"):
        M[c_] = M[c_.replace("_used", "")]
    M["cut_trimmed"] = False
    M["hitter_track_id"], M["hitter_side"] = np.nan, ""
    M["hitter_swing"], M["hitter_margin"], M["n_unmeasured"] = np.nan, np.nan, np.nan
    for c_ in ("near_track", "near_swing", "near_margin", "far_track", "far_swing", "far_margin"):
        M[c_] = np.nan
    M["side_source"], M["rally_parity_conf"] = "", np.nan
    spans = build_spans(M, mask)
    print(f"\n=== {game}: {n_all} shots in shots.csv ===")
    print(f"  eligible after timestamp + camera checks: {n_elig}")
    for k, v in pre_drops.items():
        print(f"  dropped before pose: {v:4d}  {k}")
    print(f"  selected for pose: {int(mask.sum())} shots in {len(spans)} spans "
          f"({sum(s['t1'] - s['t0'] for s in spans):.0f} s of video)")
    summary = {"game": game, "shots_total": n_all, "eligible": n_elig, "dropped_before_pose": pre_drops,
               "selected": int(mask.sum()), "spans": len(spans)}
    if a.dry_run or not len(spans):
        M.to_csv(out / "shots_manifest.csv", index=False)
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        return summary

    row0 = games_df[games_df.game_id == game].iloc[0]
    yt = row0.youtube_id
    local = a.video
    fs = 0.0
    if a.video_dir:                                  # one pre-downloaded section per game (prefetch_videos.py)
        meta = Path(a.video_dir) / f"{game}.json"
        if not meta.exists():
            raise FileNotFoundError(f"no verified video for {game} in {a.video_dir}; run scripts/prefetch_videos.py")
        meta = json.loads(meta.read_text())
        local = meta["video"]
        if not Path(local).exists() or meta["youtube_id"] != yt:
            raise ValueError(f"{local} is missing or is not video {yt} (games.csv)")
        fs = float(meta["start"])
    elif local:
        fs = a.file_start if a.file_start is not None else \
            float(pd.to_numeric(row0.get("file_start_sec"), errors="coerce") or 0.0)
    if local:
        print(f"  local video {local}, starts at YouTube t={fs}s")
    cache = DATA / "shots" / game

    det = None
    if a.rescore:
        z = np.load(out / "pose.npz")
        det = {k: z[k] for k in ("t", "span_id", "track_id", "box", "box_conf", "kpts")}
        print(f"  --rescore: using saved detections ({len(det['t'])} rows) from {out / 'pose.npz'}")
    T, SP, TID, BOX, CF, KP = [], [], [], [], [], []
    src_of, wh_of, fps_of, ftimes_of = {}, {}, {}, {}
    device, t_run, seg_id = None, time.time(), 0
    parts = out / "spans"; parts.mkdir(exist_ok=True)
    n_resumed = n_failed = 0
    for s in spans:
        shot_ids = [str(M.at[i, "shot_id"]) for i in s["idx"]]
        sig = json.dumps(dict(shots=shot_ids, t=[round(float(s["t0"]), 3), round(float(s["t1"]), 3)], model=a.model,
                              imgsz=a.imgsz, conf=a.conf, far_crop=not a.no_far_crop, camera=desc,
                              **({"full_pose": str(a.full_pose)} if a.full_pose else {})), sort_keys=True)   # old keys unchanged
        part = parts / f"{shot_ids[0]}.npz"
        try:
            if part.exists() and not a.rescore:
                z = np.load(part)
                info = json.loads(str(z["info"]))
                if info["sig"] == sig:
                    src = tuple(info["src"])
                    for g in info["segments"]:
                        key, seg_id = seg_id, seg_id + 1
                        for sid, lo, hi, trimmed in g["shots"]:
                            i = s["idx"][shot_ids.index(sid)]
                            M.at[i, "span_id"], M.at[i, "win_start_used"], M.at[i, "win_end_used"] = key, lo, hi
                            M.at[i, "cut_trimmed"] = trimmed
                        src_of[key], wh_of[key], fps_of[key], ftimes_of[key] = src, tuple(info["wh"]), info["fps"], info["ftimes"]
                        m = z["seg"] == g["local"]
                        T.append(z["t"][m]); SP.append(np.full(int(m.sum()), key)); TID.append(z["track_id"][m])
                        BOX.append(z["box"][m]); CF.append(z["box_conf"][m]); KP.append(z["kpts"][m])
                    n_resumed += 1
                    continue
            if local:
                path, src_start, seek = Path(local), fs, True
            else:
                src_start = round(max(0.0, s["t0"] - 0.5), 2)  # yt-dlp cuts at the 2-decimal start
                end = round(s["t1"] + 0.5, 2)
                path, seek = cache / f"span{s['id']:03d}_{src_start:.2f}_{end:.2f}.mp4", False
                other = sorted(cache.glob(f"span*_{src_start:.2f}_{end:.2f}.mp4"))   # same times, different span number
                if not path.exists() and other:
                    path = other[0]
                legacy = cache / f"span{s['id']:03d}_{src_start:.2f}.mp4"   # older naming: reuse only if it covers the span
                if not path.exists() and legacy.exists() and clip_seconds(legacy) >= end - src_start - 0.15:
                    path = legacy
                if not path.exists():
                    if a.rescore:
                        sys.exit(f"--rescore needs cached clip {path}")
                    GG.download_section(yt, src_start, s["t1"] + 0.5, path, a.max_height)
            cuts, ftimes, fps, wh = scan_span(path, src_start, seek, s["t0"], s["t1"], a.cut_thresh)
            groups = {}
            for i in s["idx"]:
                c = M.at[i, "contact_sec"]
                lo_b = max([x for x in cuts if x <= c], default=-np.inf)
                hi_b = min([x for x in cuts if x > c], default=np.inf)
                M.at[i, "win_start_used"] = max(M.at[i, "win_start"], lo_b)
                M.at[i, "win_end_used"] = min(M.at[i, "win_end"], hi_b - 1.0 / fps)
                M.at[i, "cut_trimmed"] = bool(lo_b > -np.inf or hi_b < np.inf)
                groups.setdefault((lo_b, hi_b), []).append(i)
            segments, rows = [], []
            for local_k, idxs in enumerate(groups.values()):
                if a.rescore:
                    key = s["id"]
                else:
                    key, seg_id = seg_id, seg_id + 1
                for i in idxs:
                    M.at[i, "span_id"] = key
                segments.append(dict(local=local_k, shots=[[str(M.at[i, "shot_id"]), float(M.at[i, "win_start_used"]),
                                     float(M.at[i, "win_end_used"]), bool(M.at[i, "cut_trimmed"])] for i in idxs]))
                src_of[key], wh_of[key], fps_of[key], ftimes_of[key] = (str(path), src_start, seek), wh, fps, ftimes
                # a shot too close to a cut will be dropped by judge_shot, so don't spend pose time on it
                ok_idx = [i for i in idxs if M.at[i, "contact_sec"] - M.at[i, "win_start_used"] >= a.min_pre
                          and M.at[i, "win_end_used"] - M.at[i, "contact_sec"] >= a.min_post]
                if a.rescore or not ok_idx:
                    continue
                if device is None and not a.full_pose:
                    device = RP.choose_device(a.device, a.model, path)
                    print(f"  pose device: {device}")
                t0_ = min(M.at[i, "win_start_used"] for i in ok_idx)
                t1_ = max(M.at[i, "win_end_used"] for i in ok_idx)
                seg_rows = (segment_from_full_pose(a.full_pose, t0_, t1_) if a.full_pose else
                            run_segment(a.model, device, path, src_start, seek, t0_, t1_, a.imgsz, a.conf,
                                        far_crop=not a.no_far_crop))
                for t, tid, bx, cf, kp in seg_rows:
                    n = len(tid)
                    T.append(np.full(n, t)); SP.append(np.full(n, key)); TID.append(tid)
                    BOX.append(bx); CF.append(cf); KP.append(kp)
                    rows.append((local_k, t, tid, bx, cf, kp))
            if not a.rescore:                      # checkpoint: written to a temp name first, so it is never half a file
                cat = lambda xs, shape: np.concatenate(xs) if xs else np.zeros(shape)
                tmp = parts / f"{shot_ids[0]}.tmp.npz"
                np.savez_compressed(
                    tmp, info=json.dumps(dict(sig=sig, src=[str(path), float(src_start), bool(seek)], wh=list(wh),
                                              fps=float(fps), ftimes=[float(x) for x in ftimes], segments=segments)),
                    seg=cat([np.full(len(r[2]), r[0]) for r in rows], (0,)), t=cat([np.full(len(r[2]), r[1]) for r in rows], (0,)),
                    track_id=cat([r[2] for r in rows], (0,)), box=cat([r[3] for r in rows], (0, 4)),
                    box_conf=cat([r[4] for r in rows], (0,)), kpts=cat([r[5] for r in rows], (0, 17, 3)))
                tmp.replace(part)
        except KeyboardInterrupt:
            raise
        except Exception as e:                     # one bad span must not lose the game
            n_failed += 1
            print(f"  span {s['id'] + 1}/{len(spans)} FAILED: {type(e).__name__}: {e}", flush=True)
            for i in s["idx"]:
                M.at[i, "status"] = "dropped"
                M.at[i, "reason"] = "video unavailable (download failed)" if "yt-dlp" in str(e) else \
                    f"processing error ({type(e).__name__})"
            continue
        print(f"  span {s['id'] + 1}/{len(spans)} done ({len(cuts)} cuts, {(time.time() - t_run) / 60:.1f} min elapsed)",
              flush=True)
    if n_resumed:
        print(f"  resumed {n_resumed} finished spans from {parts}")
    summary["spans_failed"] = n_failed
    if a.pose_only:                                 # checkpoints only; judging and outputs come from a later full call
        return summary

    if not a.rescore:
        cat = lambda xs, shape: np.concatenate(xs) if xs else np.zeros(shape)
        det = {"t": cat(T, (0,)), "span_id": cat(SP, (0,)).astype(np.int32), "track_id": cat(TID, (0,)).astype(np.int32),
               "box": cat(BOX, (0, 4)).astype(np.float32), "box_conf": cat(CF, (0,)).astype(np.float32),
               "kpts": cat(KP, (0, 17, 3)).astype(np.float32)}
        np.savez_compressed(out / "pose.npz", **det, fps=DEFAULT_FPS, game=game, model=a.model, imgsz=a.imgsz,
                            conf=a.conf, device=str(device))
    for i in M.index[mask & (M.status == "eligible")]:
        key = int(M.at[i, "span_id"])
        if key not in src_of:
            continue
        sd = {k: v[det["span_id"] == key] for k, v in det.items()}
        judge_shot(M, i, sd, ftimes_of[key], wh_of[key], fps_of[key], a)

    if a.side_csv:
        sc = pd.read_csv(a.side_csv, low_memory=False)
        n_given = apply_known_sides(M, a, dict(zip(sc.shot_id.astype(str), sc.hitter_side)))
        print(f"  hitter side given for {n_given} shots from {a.side_csv}; rally parity not used")
    elif a.rally_parity:
        nr, na = apply_rally_parity(M, a)
        print(f"  rally parity: {nr} rallies, {na} too ambiguous to assign a side")
    add_court_positions(M, det, wh_of)
    sel = M[mask]
    # overlays: a mix of kept and dropped shots, evenly spaced
    for status in ("ok", "dropped"):
        pool = sel[(sel.status == status) & sel.span_id.isin(list(src_of))].sort_values("contact_sec")
        if len(pool):
            pick = pool.iloc[np.unique(np.linspace(0, len(pool) - 1, min(a.overlays, len(pool))).round().astype(int))]
            for _, r in pick.iterrows():
                key = int(r.span_id); path, src_start, seek = src_of[key]
                render_overlay(path, src_start, seek, {k: v[det["span_id"] == key] for k, v in det.items()}, r,
                               wh_of[key], out / "overlays" / f"{r.shot_id}.mp4", fps_of[key])
    summary.update({"processed_ok": int((sel.status == "ok").sum()),
                    "dropped_after_pose": sel[sel.status == "dropped"].reason.str.replace(r"\(.*\)", "", regex=True)
                    .value_counts().to_dict(),
                    "n_players_distribution": sel.n_players.value_counts().sort_index().to_dict(),
                    "hitter_side": sel[sel.status == "ok"].hitter_side.value_counts().to_dict(),
                    "device": str(device), "imgsz": a.imgsz, "conf": a.conf,
                    "minutes": round((time.time() - t_run) / 60, 1)})
    M.to_csv(out / "shots_manifest.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=int))
    print(f"  RESULT {game}: {summary['processed_ok']} ok / {len(sel)} selected; dropped: "
          f"{summary['dropped_after_pose'] or 'none'}; hitter side of ok shots: {summary['hitter_side']}")
    return summary


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", nargs="+", required=True)
    ap.add_argument("--pkl", default=str(REPO / "pkl"))
    ap.add_argument("--camera-config", default=None, help="court geometry per video (default configs/cameras.json)")
    ap.add_argument("--out-dir", default=str(REPO / "outputs" / "shot_pose"))
    ap.add_argument("--sample", type=int, default=20, help="process N evenly spaced eligible shots per game; 0 = all")
    ap.add_argument("--pre", type=float, default=1.0, help="seconds before contact")
    ap.add_argument("--post", type=float, default=0.5, help="seconds after contact")
    ap.add_argument("--csv-tol", type=float, default=1.0, help="max |hand label - shots.csv| to trust a csv rally")
    ap.add_argument("--video-dir", help="folder of <game>.mp4 + <game>.json from prefetch_videos.py (no downloading)")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                    help="skip finished games (finished spans are always reused from <game>/spans/)")
    ap.add_argument("--full-pose", help="folder from run_full_pose.py (one game, whole video): read detections from it "
                    "instead of running pose per span. Frame timing and camera must match the folder's meta.json")
    ap.add_argument("--side-csv", help="csv with shot_id,hitter_side (near/far) for this game; replaces the rally-parity guess")
    ap.add_argument("--pose-only", action="store_true", help="run pose and write span checkpoints, nothing else")
    ap.add_argument("--log", help="append one line per finished/failed game to this file")
    ap.add_argument("--video", help="local mp4 of the whole match instead of downloading each window")
    ap.add_argument("--file-start", type=float, help="YouTube s where --video starts (default: games.csv)")
    ap.add_argument("--max-height", type=int, default=1080)
    ap.add_argument("--model", default="yolo11m-pose.pt")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--imgsz", type=int, default=1920)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--no-far-crop", action="store_true",
                    help="skip the extra upscaled far-court detection pass (faster, finds fewer far players)")
    ap.add_argument("--rescore", action="store_true", help="skip pose; re-judge shots from saved pose.npz + cached clips")
    ap.add_argument("--cut-thresh", type=float, default=25.0, help="mean abs gray diff (0-255) that counts as a camera cut")
    ap.add_argument("--min-pre", type=float, default=0.5, help="min seconds of cut-free footage before contact")
    ap.add_argument("--min-post", type=float, default=0.1, help="min seconds of cut-free footage after contact")
    ap.add_argument("--min-track-conf", type=float, default=0.35, help="min mean det conf of a hitter candidate")
    ap.add_argument("--abs-wrist", action="store_true", help="measure wrist speed in the image, not relative to the shoulder")
    ap.add_argument("--rally-parity", action=argparse.BooleanOptionalAction, default=True,
                    help="infer each rally's hitter side from shot-number parity (shots alternate sides) instead of per "
                         "shot (default on; --no-rally-parity for the per-shot gate)")
    ap.add_argument("--parity-min-shots", type=int, default=4, help="measured shots a rally needs for parity inference")
    ap.add_argument("--parity-min-conf", type=float, default=0.2, help="min mean evidence agreement for a rally to be assigned")
    ap.add_argument("--min-swing-parity", type=float, default=1.0, help="min swing for the hitter once the side is known")
    ap.add_argument("--rally-shots", type=int, default=0,
                    help="sample whole rallies, evenly spaced through the game, until about this many shots (instead of --sample)")
    ap.add_argument("--rallies", type=int, nargs="+", help="only process every eligible shot of these rally numbers")
    ap.add_argument("--min-swing", type=float, default=1.5, help="min peak wrist speed (body-heights/s) for the hitter")
    ap.add_argument("--allow-unmeasured", action="store_true",
                    help="don't drop a shot just because some tracked player's wrists were not measurable")
    ap.add_argument("--min-margin", type=float, default=1.2, help="best swing must exceed runner-up by this factor")
    ap.add_argument("--min-person-px", type=float, default=80, help="min median box height (px) of a player track")
    ap.add_argument("--no-court-filter", action="store_true", help="count every persistent person, not just those on/near the court")
    ap.add_argument("--persist", type=float, default=0.7, help="fraction of window frames a player track must cover")
    ap.add_argument("--overlays", type=int, default=3, help="overlay videos per game, for each of ok and dropped shots")
    ap.add_argument("--dry-run", action="store_true", help="manifest + counts only, no video or pose")
    return ap


def main():
    a = build_parser().parse_args()

    games_df = pd.read_csv(Path(a.pkl) / "games.csv")
    def log(line):
        if a.log:
            with open(a.log, "a") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}\n")

    results = []
    for g in a.game:
        done = Path(a.out_dir) / g / "DONE"
        want = f"{a.sample} {a.rallies} {a.rally_shots}"
        if a.resume and done.exists() and done.read_text() == want:
            print(f"\n=== {g}: already finished, skipping ===")
            log(f"{g} already finished, skipped")
            continue
        done.unlink(missing_ok=True)
        try:
            res = process_game(g, a, games_df)
            if "skipped" in res:
                log(f"{g} SKIPPED: {res['skipped']}")
            else:
                log(f"{g} OK kept {res.get('processed_ok', 0)}/{res['selected']} spans_failed={res.get('spans_failed', 0)} "
                    f"minutes={res.get('minutes', 0)} dropped={res.get('dropped_after_pose', {})}")
                if not a.dry_run and not a.pose_only and not res.get("spans_failed"):
                    done.write_text(want)
        except KeyboardInterrupt:
            raise
        except BaseException as e:                  # includes sys.exit() inside a game
            traceback.print_exc()
            res = {"game": g, "failed": f"{type(e).__name__}: {e}"}
            log(f"{g} FAILED: {res['failed']}")
        results.append(res)
    print("\nSUMMARY")
    for s in results:
        print(json.dumps(s, default=int))


if __name__ == "__main__":
    main()
