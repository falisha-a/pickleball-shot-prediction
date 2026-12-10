#!/usr/bin/env python3
"""Part C: shot-type classification from the hitter's pre-contact pose, plus the "how early" analysis.

INPUT (read only)
    outputs/shot_pose_final/<game>/{shots_manifest.csv, pose.npz}   from scripts/run_shot_pose.py
    pkl/shots.csv                                                    shot labels (only used for the labels)
  Only shots with status == "ok" (a hitter track was found) are used.

LABELS  combined label = shot_type, falling back to shot_type_orig when shot_type is empty. (In newer games
    dink/drop/drive/serve/return exist only in shot_type_orig; shot_type only refines "O" shots into HB, tzApp,
    tzRep, Res, U. In G4/G6 an empty shot_type with orig "O" is an unrefined "other" shot, not a missing label.)
CLASSES  (combined label -> class; group decision: speed-up = SP only, hand battle goes to "other")
    SE -> serve   R -> return   tsDrv -> drive   tsDrp -> drop   D -> dink   SP -> speed-up
    O, HB, Res, tzApp, tzRep, tsL, L, E, A, OH -> "other (incl. hand battle)"      U (unknown) -> left out
    Pass --no-other to leave the "other" class out of the main task entirely.

SPLIT   by game, from configs/split.json (--split-config): test / val / train games (plus "train_before N" and
    "exclude"). Models are fitted on train games only and scored on val and on test (--cv split). No game ids are
    hardcoded here. If no val/test game has pose yet, --cv auto falls
    back to leave-one-rally-out (--cv loro forces it; it is also the fallback when too little data).
WHAT IS EVALUATED
    * main task  : rally shots 3+  -> drive / drop / dink / speed-up   (leave-one-rally-out CV)
      also reported separately for shot 3 only and shots 4+ (drop and drive only ever occur as shot 3, so shot
      number alone nearly gives them away; shots 4+ are the fair test of the pose).
    * serve vs return (shots 1-2) is a separate table: shot number gives those away, so it is NOT mixed in.

MODELS
    majority       always predicts the most common training class
    context LR     logistic regression on context only: shot-number-in-rally and the previous shot's class
    pose LR / RF   logistic regression / random forest on hand-crafted pose features (below)
    pose+ctx RF    extra: the pose features plus the context features

POSE FEATURES  (hitter track only, all lengths divided by the hitter's torso length so near and far players compare)
    wrist_h        height of the hitting wrist above the hip line      (>0 = above the hips)
    wrist_speed    speed of the hitting wrist relative to its shoulder over the last 5 frames (torso lengths / s)
    wrist_h_d10    change of wrist_h over the last 10 frames (is the paddle rising or dropping?)
    elbow          elbow angle in degrees (shoulder-elbow-wrist)
    lean           torso lean from vertical in degrees (shoulder midpoint vs hip midpoint)
    stance         horizontal distance between the ankles
    near           1 if the hitter is on the near side of the net (perspective differs)
  The "hitting wrist" is the one that moved faster (relative to its shoulder) over the last 5 frames.
  Missing keypoints become NaN and are filled with the training-fold median.

HOW EARLY (--ks 0 5 10 15)
    for each k the sequence is cut to end k frames BEFORE contact (k=0 sees everything up to contact; k=15 is
    ~0.5 s earlier). Features are recomputed from that shorter sequence and the models rerun. The context
    baselines don't depend on k, so they are flat lines. All k use the same set of shots, so they are comparable.

OUTPUT  (then runs make_presentation_figs.py -> outputs/presentation/; --no-figs to skip)
        outputs/shot_type/: results.csv, confusion_<model>_k<k>.png/.csv, macro_f1_vs_k.png, summary.json
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
FPS = 29.97
OTHER = "other (incl. hand battle)"
# group decision: speed-up = SP only; HB (hand battle) and every other rare/unrefined code are "other". U (unknown) is excluded.
OTHER_CODES = ["O", "HB", "Res", "tzApp", "tzRep", "tsL", "L", "E", "A", "OH"]
MAP = {"SE": "serve", "R": "return", "tsDrv": "drive", "tsDrp": "drop", "D": "dink", "SP": "speed-up",
       **{c: OTHER for c in OTHER_CODES}}
MAIN = ["drive", "drop", "dink", "speed-up", OTHER]
CTX_CLASSES = ["serve", "return", "drive", "drop", "dink", "speed-up", "other", "unk"]
FEATS_V1 = ["wrist_h", "wrist_speed", "wrist_h_d10", "elbow", "lean", "stance", "near"]
# v2 adds: wrist height vs the shoulder, the wrist's path over the whole window (height and speed at the start, middle
# and end), and the hitter's position in the image (feet x, y). The hitting hand comes from player.csv dom_hand.
FEATS_V2 = FEATS_V1 + ["wrist_vs_shoulder", "h_start", "h_mid", "h_end", "v_start", "v_mid", "v_end"]   # final model: no court position
FEATS_V2POS = FEATS_V2 + ["feet_x", "feet_y"]     # experiment only: adds the hitter's image position (can leak player habits)
FEATS = FEATS_V1   # set from --features in main()
IMG_W, IMG_H = 1920.0, 1080.0   # pose runs use 1080p frames; boxes are in these pixels
KMIN = 0.3   # min keypoint confidence


# ----------------------------------------------------------------------------- data
def combined_labels(S):
    """{(game, rally_nbr, shot_nbr): code}: shot_type, falling back to shot_type_orig when shot_type is empty."""
    code = S.shot_type.where(S.shot_type.notna() & (S.shot_type.astype(str).str.strip() != ""), S.shot_type_orig)
    return {(g, r, n): c for g, r, n, c in zip(S.game_id, S.rally_nbr, S.shot_nbr, code) if isinstance(c, str)}


def load_split(path):
    """configs/split.json -> function game_id -> 'train' | 'val' | 'test' | 'unused'."""
    cfg = json.loads(Path(path).read_text())
    num = lambda g: int(g[1:]) if g[1:].isdigit() else 10 ** 9
    def which(g):
        if g in cfg.get("exclude", []):
            return "unused"
        if g in cfg.get("test", []):
            return "test"
        if g in cfg.get("val", []):
            return "val"
        if g in cfg.get("train", []) or ("train_before" in cfg and num(g) < cfg["train_before"]):
            return "train"
        return "unused"
    return which, cfg


def label_counts(pkl):
    """class counts per game over ALL of shots.csv (labels only, no pose needed), with the combined label."""
    S = pd.read_csv(Path(pkl) / "shots.csv")
    code = S.shot_type.where(S.shot_type.notna() & (S.shot_type.astype(str).str.strip() != ""), S.shot_type_orig)
    S["cls"] = [MAP.get(c, "unknown/unmapped (excluded)") if isinstance(c, str) else "no label" for c in code]
    return pd.crosstab(S.game_id, S.cls)


def load_shots(runs, pkl):
    """One row per kept shot with its class, context and the hitter's keypoint track."""
    lab = combined_labels(pd.read_csv(Path(pkl) / "shots.csv"))
    pl = pd.read_csv(Path(pkl) / "player.csv")
    hand_of = dict(zip(pl.player_id, pl.dom_hand))
    rows, seen = [], set()
    for run in runs:
        for gdir in sorted(Path(run).iterdir()):
            if not (gdir / "shots_manifest.csv").exists() or not (gdir / "pose.npz").exists():
                continue
            game = gdir.name
            M = pd.read_csv(gdir / "shots_manifest.csv")
            z = np.load(gdir / "pose.npz")
            det = {k: z[k] for k in ("t", "span_id", "track_id", "kpts", "box")}
            M = M[(M.status == "ok") & M.hitter_track_id.notna()]
            for r in M.itertuples():
                if (game, r.shot_id) in seen:
                    continue
                seen.add((game, r.shot_id))
                m = (det["span_id"] == int(r.span_id)) & (det["track_id"] == int(r.hitter_track_id))
                o = np.argsort(det["t"][m])
                prev = lab.get((game, r.rally_nbr, r.shot_nbr - 1))
                rows.append(dict(game=game, shot_id=r.shot_id, player=r.player_id, rally=f"{game}_{r.rally_nbr}", shot_nbr=int(r.shot_nbr),
                                 contact=float(r.contact_sec), near=1.0 if r.hitter_side == "near" else 0.0,
                                 cls=MAP.get(lab.get((game, r.rally_nbr, r.shot_nbr))),
                                 prev=("unk" if not isinstance(prev, str) else MAP.get(prev, "other")),
                                 hand=hand_of.get(r.player_id) if hand_of.get(r.player_id) in ("R", "L") else None,
                                 t=det["t"][m][o], kp=det["kpts"][m][o], box=det["box"][m][o]))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- features
def _ok(kp, j):
    return kp[:, j, 2] >= KMIN


def pose_features(t, kp, contact, k, near, hand=None, box=None, v2=False):
    """Feature vector (dict) from the hitter's track, using only frames up to contact - k frames. None if unusable."""
    te = contact - k / FPS
    m = t <= te + 0.5 / FPS
    t, kp = t[m], kp[m]
    box = box[m] if box is not None else None
    if len(t) < 6 or te - t[-1] > 3 / FPS:       # track too short, or it ended well before the cut-off
        return None
    both = _ok(kp, 5) & _ok(kp, 6) & _ok(kp, 11) & _ok(kp, 12)
    sh_mid, hip_mid = kp[:, 5:7, :2].mean(1), kp[:, 11:13, :2].mean(1)
    L = np.linalg.norm(sh_mid - hip_mid, axis=1)
    L = np.where(both, L, np.nan)
    Lm = np.nanmedian(L) if np.isfinite(L).any() else np.nan
    if not np.isfinite(Lm) or Lm < 5:
        return None

    last = t >= te - 5.5 / FPS                   # "last 5 frames"
    speed = []
    for w, sh in ((9, 5), (10, 6)):
        p = (kp[:, w, :2] - kp[:, sh, :2]) / Lm  # wrist relative to its own shoulder
        p[~(_ok(kp, w) & _ok(kp, sh))] = np.nan
        pl, tl = p[last], t[last]
        v = np.linalg.norm(np.diff(pl, axis=0), axis=1) / np.maximum(np.diff(tl), 1e-3)
        speed.append(np.nanmean(v) if np.isfinite(v).any() else np.nan)
    speed = np.array(speed)
    side = int(np.nanargmax(speed)) if np.isfinite(speed).any() else int(np.argmax([_ok(kp, 9).mean(), _ok(kp, 10).mean()]))
    if v2 and hand in ("R", "L"):
        side = 1 if hand == "R" else 0                      # COCO: 9 = left wrist, 10 = right wrist (the person's own side)
    w, sh, el = 9 + side, 5 + side, 7 + side

    def wrist_h(idx):
        if not (_ok(kp, w)[idx] and _ok(kp, 11)[idx] and _ok(kp, 12)[idx]):
            return np.nan
        return float((kp[idx, 11:13, 1].mean() - kp[idx, w, 1]) / Lm)

    n = len(t)
    h_now = wrist_h(n - 1)
    j = int(np.argmin(np.abs(t - (t[-1] - 10 / FPS))))
    h_old = wrist_h(j) if t[-1] - t[j] > 6 / FPS else np.nan
    elbow = np.nan
    if _ok(kp, w)[-1] and _ok(kp, sh)[-1] and _ok(kp, el)[-1]:
        a, b = kp[-1, sh, :2] - kp[-1, el, :2], kp[-1, w, :2] - kp[-1, el, :2]
        elbow = float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9), -1, 1))))
    lean = np.nan
    if both[-1]:
        d = sh_mid[-1] - hip_mid[-1]
        lean = float(np.degrees(np.arctan2(abs(d[0]), -d[1])))
    stance = float(abs(kp[-1, 15, 0] - kp[-1, 16, 0]) / Lm) if _ok(kp, 15)[-1] and _ok(kp, 16)[-1] else np.nan
    out = dict(wrist_h=h_now, wrist_speed=float(speed[side]) if np.isfinite(speed[side]) else np.nan,
               wrist_h_d10=h_now - h_old if np.isfinite(h_now) and np.isfinite(h_old) else np.nan,
               elbow=elbow, lean=lean, stance=stance, near=near)
    if not v2:
        return out
    # --- v2: wrist vs shoulder, whole-window path (feet_x/feet_y are computed only for the v2pos experiment)
    out["wrist_vs_shoulder"] = float((kp[-1, sh, 1] - kp[-1, w, 1]) / Lm) if _ok(kp, w)[-1] and _ok(kp, sh)[-1] else np.nan
    hs = np.array([wrist_h(i) for i in range(n)])                       # wrist height above hip for every frame
    p = (kp[:, w, :2] - kp[:, sh, :2]) / Lm
    p[~(_ok(kp, w) & _ok(kp, sh))] = np.nan
    v = np.r_[np.nan, np.linalg.norm(np.diff(p, axis=0), axis=1) / np.maximum(np.diff(t), 1e-3)]   # arm speed per frame
    thirds = np.array_split(np.arange(n), 3)
    for name, ix in zip(("start", "mid", "end"), thirds):
        out[f"h_{name}"] = float(np.nanmedian(hs[ix])) if np.isfinite(hs[ix]).any() else np.nan
        out[f"v_{name}"] = float(np.nanmean(v[ix])) if np.isfinite(v[ix]).any() else np.nan
    if box is not None and len(box):
        out["feet_x"] = float(np.median((box[-5:, 0] + box[-5:, 2]) / 2) / IMG_W)
        out["feet_y"] = float(np.median(box[-5:, 3]) / IMG_H)
    else:
        out["feet_x"] = out["feet_y"] = np.nan
    return out


def context_matrix(df):
    """shot is-3rd, shot number (capped at 10, scaled), one-hot of the previous shot's class."""
    X = [(df.shot_nbr == 3).astype(float), df.shot_nbr.clip(upper=10) / 10]
    X += [(df.prev == c).astype(float) for c in CTX_CLASSES]
    return np.column_stack(X)


# ----------------------------------------------------------------------------- models / evaluation
def make_models():
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    lr = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))
    rf = lambda: make_pipeline(SimpleImputer(strategy="median"),
                               RandomForestClassifier(200, min_samples_leaf=2, class_weight="balanced",
                                                      random_state=0, n_jobs=2))
    # name -> (estimator factory, which inputs: pose / ctx / both)
    return {"majority": (lambda: DummyClassifier(strategy="most_frequent"), "ctx"),
            "context LR": (lr, "ctx"), "pose LR": (lr, "pose"), "pose RF": (rf, "pose"), "pose+ctx RF": (rf, "both")}


def loro_predict(make, X, y, groups):
    """Leave-one-rally-out: train on every other rally, predict this one."""
    pred = np.empty(len(y), dtype=object)
    for g in np.unique(groups):
        te = groups == g
        est = make()
        est.fit(X[~te], y[~te])
        pred[te] = est.predict(X[te])
    return pred


def score(y, p, labels=None):
    """accuracy, macro F1, balanced accuracy (mean per-class recall over the classes present in y)"""
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    labels = labels or sorted(set(y))
    return (accuracy_score(y, p), f1_score(y, p, labels=labels, average="macro", zero_division=0),
            balanced_accuracy_score(y, p) if len(set(y)) > 1 else accuracy_score(y, p))


def split_predict(make, X, y, df):
    """Fit on the train games, predict the val and test games (None for the train rows)."""
    pred = np.empty(len(y), dtype=object)
    tr = (df.split == "train").to_numpy()
    est = make(); est.fit(X[tr], y[tr])
    pred[~tr] = est.predict(X[~tr])
    return pred


def bootstrap_std(y, p, rallies, classes, B=200, seed=0):
    """Std of accuracy and macro F1 when whole rallies are resampled with replacement (B times) from the out-of-fold
    predictions. Leave-one-rally-out folds are single rallies, whose own macro F1 is meaningless (one or two classes),
    so this is the uncertainty we report instead of a std over folds."""
    rng = np.random.default_rng(seed)
    idx = {r: np.flatnonzero(rallies == r) for r in np.unique(rallies)}
    keys = list(idx)
    accs, f1s = [], []
    for _ in range(B):
        ii = np.concatenate([idx[keys[j]] for j in rng.integers(0, len(keys), len(keys))])
        a_, f_, _ = score(y[ii], p[ii], [c for c in classes if (y[ii] == c).any()])
        accs.append(a_); f1s.append(f_)
    return float(np.std(accs)), float(np.std(f1s))


def run_task(df, classes, ks, name, models, cv="loro"):
    """Evaluate every model for every k on df (already restricted to this task's shots).
    cv='loro': leave-one-rally-out over all shots. cv='split': train on df.split=='train', score val and test."""
    groups = df.rally.to_numpy()
    y = df.cls.to_numpy()
    Xc = context_matrix(df)
    evals = {"loro": np.ones(len(df), bool)} if cv == "loro" else \
        {e: (df.split == e).to_numpy() for e in ("val", "test") if (df.split == e).any()}
    rows, preds = [], {}
    for k in ks:
        P = np.array([[f[c] for c in FEATS] for f in df[f"f{k}"]], float)
        for mname, (make, inp) in models.items():
            if mname in ("majority", "context LR") and k != ks[0]:
                preds[(mname, k)] = preds[(mname, ks[0])]          # context-only: same for every k
                continue
            X = {"ctx": Xc, "pose": P, "both": np.column_stack([P, Xc])}[inp]
            preds[(mname, k)] = loro_predict(make, X, y, groups) if cv == "loro" else split_predict(make, X, y, df)
        for mname in models:
            p = preds[(mname, k)]
            for ev, em in evals.items():
                subsets = {"all": em}
                if name == "rally 3+":
                    subsets.update({"shot 3 only": em & (df.shot_nbr == 3).to_numpy(), "shots 4+": em & (df.shot_nbr >= 4).to_numpy()})
                for sname, m in subsets.items():
                    if m.sum() == 0:
                        continue
                    present = [c for c in classes if (y[m] == c).any()]
                    acc, f1, bal = score(y[m], p[m], present)
                    acc_sd, f1_sd = bootstrap_std(y[m], p[m], groups[m], present)
                    rows.append(dict(task=name, eval=ev, subset=sname, model=mname, k=k, n=int(m.sum()),
                                     n_rallies=int(len(set(groups[m]))), accuracy=round(acc, 3), acc_std=round(acc_sd, 3), balanced_acc=round(bal, 3),
                                     macro_f1=round(f1, 3), f1_std=round(f1_sd, 3), small_n=bool(m.sum() < 30)))
    return rows, preds, evals


def confusion(y, p, classes, title, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y, p, labels=classes)
    pd.DataFrame(cm, index=[f"true {c}" for c in classes], columns=[f"pred {c}" for c in classes]).to_csv(path.with_suffix(".csv"))
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=35, ha="right"); ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def f1_plot(res, task, subset, path, title, ev):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = res[(res.task == task) & (res.subset == subset) & (res["eval"] == ev)]
    fig, ax = plt.subplots(figsize=(6, 4))
    for mname, g in r.groupby("model", sort=False):
        g = g.sort_values("k")
        base = mname in ("majority", "context LR")
        ax.errorbar(g.k, g.macro_f1, yerr=None if base else g.f1_std, marker="o", capsize=3, ls="--" if base else "-", label=mname)
    ax.set_xlabel("frames before contact where the sequence ends (k)\n(15 frames = 0.5 s)")
    ax.set_ylabel("macro F1"); ax.set_title(title, fontsize=10); ax.set_ylim(0, 1)
    ax.set_xticks(sorted(r.k.unique())); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=[str(REPO / "outputs" / "shot_pose_final")],
                    help="run_shot_pose output dirs (each holds <game>/shots_manifest.csv + pose.npz)")
    ap.add_argument("--pkl", default=str(REPO / "pkl"))
    ap.add_argument("--out-dir", default=str(REPO / "outputs" / "shot_type"))
    ap.add_argument("--ks", type=int, nargs="+", default=[0, 5, 10, 15])
    ap.add_argument("--cv", choices=["auto", "split", "loro"], default="auto",
                    help="split = train/val/test by game; loro = leave-one-rally-out; auto = split when a val or test game has pose")
    ap.add_argument("--figs-dir", default=str(REPO / "outputs" / "presentation"), help="where make_presentation_figs.py writes")
    ap.add_argument("--no-figs", action="store_true", help="skip regenerating the presentation figures")
    ap.add_argument("--features", choices=["v1", "v2", "v2pos"], default="v2",
                    help="v1 = original 7 features, faster wrist; v2 = + dom_hand, wrist vs shoulder, whole-window path (final model); v2pos = v2 + court position (experiment only)")
    ap.add_argument("--no-other", action="store_true", help="leave the 'other (incl. hand battle)' class out of the main task")
    ap.add_argument("--split-config", default=str(REPO / "configs" / "split.json"), help="train/val/test games")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    print("1. loading kept shots (status ok) + hitter keypoints")
    df = load_shots(a.runs, a.pkl)
    print(f"   {len(df)} kept shots; with a class: {df.cls.notna().sum()}")
    df = df[df.cls.notna()].reset_index(drop=True)

    print("2. pose features for every k (sequence ends k frames before contact)")
    global FEATS
    FEATS = {"v1": FEATS_V1, "v2": FEATS_V2, "v2pos": FEATS_V2POS}[a.features]
    print(f"   feature set {a.features}: {FEATS}")
    for k in a.ks:
        df[f"f{k}"] = [pose_features(r.t, r.kp, r.contact, k, r.near, r.hand, r.box, v2=a.features != "v1") for r in df.itertuples()]
    usable = df[[f"f{k}" for k in a.ks]].apply(lambda c: c.notna()).all(axis=1)
    print(f"   {int(usable.sum())}/{len(df)} shots have features for every k (rest dropped: track too short / no torso)")
    df = df[usable].reset_index(drop=True)

    which, cfg = load_split(a.split_config)
    df["split"] = df.game.map(which)
    if (df.split == "unused").any():
        print(f"   not used (not in {Path(a.split_config).name} or excluded): {sorted(df[df.split == 'unused'].game.unique())}")
    df = df[df.split != "unused"].reset_index(drop=True)
    lc = label_counts(a.pkl); lc.to_csv(out / "label_counts_all_games.csv")
    print("\n   labels in shots.csv, class counts per game (combined label):")
    print(lc.loc[[g for g in lc.index if g in set(df.game) | set(cfg.get('val', [])) | set(cfg.get('test', []))]].to_string())
    cnt = pd.crosstab(df.cls, df.game, margins=True)
    print("\n   kept shots with pose, by class x game:\n" + cnt.to_string())
    cnt.to_csv(out / "class_counts.csv")
    has_eval = df.split.isin(["val", "test"]).any()
    cv = a.cv if a.cv != "auto" else ("split" if has_eval else "loro")
    if cv == "split" and not has_eval:
        print(f"   NOTE: no pose yet for val {cfg.get('val')} / test {cfg.get('test')} games, using leave-one-rally-out on the train games"); cv = "loro"
    print(f"\n   evaluation: {cv}; games by split: " + str(df.groupby('split').game.unique().apply(list).to_dict()))

    models = make_models()
    main_classes = [c for c in MAIN if not (a.no_other and c == OTHER)]
    rally3 = df[df.cls.isin(main_classes) & (df.shot_nbr >= 3)].reset_index(drop=True)
    sr = df[df.cls.isin(["serve", "return"]) & (df.shot_nbr <= 2)].reset_index(drop=True)
    print(f"\n3. main task (rally shots 3+): {len(rally3)} shots, {rally3.rally.nunique()} rallies")
    rows, preds, evals = run_task(rally3, main_classes, a.ks, "rally 3+", models, cv)
    if len(sr) >= 10 and sr.cls.nunique() == 2:
        print(f"4. serve vs return: {len(sr)} shots (separate, shot number gives it away)")
        r2, p2, _ = run_task(sr, ["serve", "return"], a.ks, "serve vs return", models, cv)
        rows += r2
    res = pd.DataFrame(rows)
    res.to_csv(out / "results.csv", index=False)
    pr = rally3[["game", "shot_id", "rally", "shot_nbr", "cls"]].copy()          # out-of-fold predictions, for audit
    for (mname, k), p_ in preds.items():
        pr[f"{mname}_k{k}"] = p_
    pr.to_csv(out / "predictions_rally3plus.csv", index=False)

    tag = lambda ev: "" if ev == "loro" else f"_{ev}"
    ttl = lambda ev: "leave-one-rally-out" if ev == "loro" else f"{ev} games"
    for ev, em in evals.items():
        for mname in ("pose LR", "pose RF", "context LR"):
            confusion(rally3.cls.to_numpy()[em], preds[(mname, a.ks[0])][em], main_classes, f"{mname}, k={a.ks[0]} ({ttl(ev)}, shots 3+)",
                      out / f"confusion_{mname.replace(' ', '_').replace('+', '')}_k{a.ks[0]}{tag(ev)}.png")
        f1_plot(res, "rally 3+", "all", out / f"macro_f1_vs_k{tag(ev)}.png", f"Rally shots 3+: macro F1 vs how early ({ttl(ev)})", ev)
        if ((res.subset == "shots 4+") & (res["eval"] == ev)).any():
            f1_plot(res, "rally 3+", "shots 4+", out / f"macro_f1_vs_k_shots4plus{tag(ev)}.png", f"Shots 4+ ({ttl(ev)})", ev)
        if ((res.task == "serve vs return") & (res["eval"] == ev)).any():
            f1_plot(res, "serve vs return", "all", out / f"macro_f1_vs_k_serve_return{tag(ev)}.png", f"Serve vs return, separate ({ttl(ev)})", ev)

    pd.set_option("display.width", 200)
    print("\nRESULTS")
    print(res.pivot_table(index=["task", "eval", "subset", "model"], columns="k", values=["accuracy", "macro_f1"], sort=False).to_string())
    (out / "summary.json").write_text(json.dumps({"cv": cv, "n_kept_with_class": int(len(df)), "n_rally3plus": int(len(rally3)),
                                                  "n_rallies": int(rally3.rally.nunique()), "ks": a.ks,
                                                  "class_counts_rally3plus": rally3.cls.value_counts().to_dict()}, indent=1))
    print(f"\nsaved to {out}")
    if not a.no_figs:                      # keep the presentation figures in step with every run
        import subprocess, sys
        print("regenerating presentation figures ...")
        subprocess.run([sys.executable, str(Path(__file__).with_name("make_presentation_figs.py")), "--st-dir", str(out),
                        "--run-dir", a.runs[0], "--out-dir", a.figs_dir], check=True)


if __name__ == "__main__":
    main()
