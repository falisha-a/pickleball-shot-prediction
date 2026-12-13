#!/usr/bin/env python3
"""Shot direction with pose: does the hitter's body at contact help predict left / middle / right?

    python scripts/zone_pose_model.py
    python scripts/zone_pose_model.py --zip path/to/zone_handoff_v4.zip

TARGET    left / middle / right third of next_loc_x (where the next player makes contact). Across the court this is
          almost always the same third the ball lands in; depth (kitchen/deep) is NOT predicted here because the data
          has no bounce points.
DATA      Maia's zone_handoff_v4.zip, read in place (no unzip): G35_given_sides (hitter side from Falisha's labels) and
          G22 (pipeline sides). Only shots with status ok. Labels and charted positions from pkl/shots.csv; charted model
          probabilities from outputs/zone_model/our_games_predictions.csv (run scripts/zone_model.py first). That model
          never trained on G22 or G35, so its probabilities are out of sample here.
POSE      hitter keypoints at the frame closest to contact (within --max-dt s), normalised by torso length, x components
          turned into the hitter's own left/right: shoulder line, hip line, twist, both wrists and the nose relative to
          the shoulders, wrist swing direction over +-2 frames, and the hitter's court position from pose.
          Left/right on screen is mirrored between the games' cameras, so each game's orientation is picked from the
          sign that best matches the charted loc_x.
MODELS    majority class | charted model (6-zone probabilities summed to 3) | pose only | charted + pose
          (logistic regression on standardised features). All models are scored on the SAME shots.
EVAL      5-fold cross-validation grouped by rally (no rally in train and test), repeated over 10 seeds; plus
          train-on-one-game, test-on-the-other.
OUTPUT    outputs/zone_pose_model/: results.csv, cross_game.csv, coefficients.csv, shots.csv
"""
import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
SIDES = ["left", "middle", "right"]
ZONES6 = ["left-kitchen", "left-deep", "middle-kitchen", "middle-deep", "right-kitchen", "right-deep"]
FOLDERS = {"G35": "G35_given_sides", "G22": "G22"}
COURT_W = 20.0
# COCO keypoints
NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP = 0, 5, 6, 7, 8, 9, 10, 11, 12


def third(x):
    return np.where(x < COURT_W / 3, 0, np.where(x < 2 * COURT_W / 3, 1, 2))


def kp_at(kpts, i, min_conf):
    k = kpts[i].astype(float).copy()
    k[k[:, 2] < min_conf, :2] = np.nan
    return k[:, :2]


def pose_features(z, row, sign, a):
    """Features of the hitter at contact; sign = +1 if screen-right is the hitter's right, else -1."""
    m = (z["span_id"] == row.span_id) & (z["track_id"] == row.hitter_track_id)
    idx = np.flatnonzero(m)
    nan = dict(pose_found=0)
    if len(idx) == 0:
        return nan
    t = z["t"][idx]
    order = np.argsort(t)
    idx, t = idx[order], t[order]
    j = int(np.argmin(np.abs(t - row.contact_sec)))
    if abs(t[j] - row.contact_sec) > a.max_dt:
        return nan
    k = kp_at(z["kpts"], idx[j], a.min_conf)
    sh_mid, hip_mid = np.nanmean(k[[LSH, RSH]], 0), np.nanmean(k[[LHIP, RHIP]], 0)
    torso = np.linalg.norm(sh_mid - hip_mid)
    if not np.isfinite(torso) or torso < 5:
        return nan
    rel = lambda v: (v[0] * sign / torso, v[1] / torso)
    f = dict(pose_found=1)
    for name, (p, q) in dict(sh=(LSH, RSH), hip=(LHIP, RHIP)).items():
        f[name + "_dx"], f[name + "_dy"] = rel(k[q] - k[p])
        f[name + "_width"] = np.hypot(f[name + "_dx"], f[name + "_dy"])
    f["twist"] = f["sh_dx"] - f["hip_dx"]
    for name, p in dict(lwr=LWR, rwr=RWR, lel=LEL, rel=REL, nose=NOSE).items():
        f[name + "_dx"], f[name + "_dy"] = rel(k[p] - sh_mid)
    # swing: the wrist that moves most between j-2 and j+2
    lo, hi = max(j - 2, 0), min(j + 2, len(idx) - 1)
    if hi > lo:
        k0, k1 = kp_at(z["kpts"], idx[lo], a.min_conf), kp_at(z["kpts"], idx[hi], a.min_conf)
        moves = {w: k1[w] - k0[w] for w in (LWR, RWR)}
        speed = {w: np.hypot(*v) for w, v in moves.items()}
        w = max((w for w in speed if np.isfinite(speed[w])), key=lambda w: speed[w], default=None)
        if w is not None:
            f["swing_dx"], f["swing_dy"] = rel(moves[w])
            f["swing_wrist_right"] = (1 if w == RWR else -1) * (1 if sign > 0 else -1)
    return f


def load(a):
    zf = zipfile.ZipFile(a.zip)
    shots = pd.read_csv(Path(a.pkl) / "shots.csv",
                        usecols=["shot_id", "game_id", "rally_nbr", "shot_nbr", "loc_x", "loc_y", "next_loc_x", "next_loc_y"])
    charted = pd.read_csv(a.charted)
    rows = []
    for game, folder in FOLDERS.items():
        M = pd.read_csv(io.BytesIO(zf.read(folder + "/shots_manifest.csv")))
        M = M[M.status == "ok"].drop(columns=["rally_nbr", "shot_nbr"]).merge(shots, on="shot_id")
        z = dict(np.load(io.BytesIO(zf.read(folder + "/pose.npz")), allow_pickle=False))
        near = (M.hitter_side == "near").to_numpy()
        # orientation: which way does screen x map onto the charted (hitter's own) loc_x for near hitters?
        ok = near & M.loc_x.notna().to_numpy()
        cx = M.hitter_court_x_ft.to_numpy()
        flip_near = np.corrcoef(COURT_W - cx[ok], M.loc_x[ok])[0, 1] > np.corrcoef(cx[ok], M.loc_x[ok])[0, 1]
        sign = np.where(near, -1 if flip_near else 1, 1 if flip_near else -1)  # far hitters face the other way
        print(f"{game}: {len(M)} ok shots, screen x is mirrored for {'near' if flip_near else 'far'} hitters")
        for i, r in enumerate(M.itertuples()):
            f = pose_features(z, r, sign[i], a)
            f.update(shot_id=r.shot_id, game_id=game, rally=f"{game}-{r.rally_nbr}", shot_nbr=r.shot_nbr,
                     hitter_near=int(near[i]), next_loc_x=r.next_loc_x, loc_x=r.loc_x, loc_y=r.loc_y,
                     pose_x=cx[i] if sign[i] > 0 else COURT_W - cx[i], pose_net_dist=abs(r.hitter_court_y_ft - 22))
            rows.append(f)
    d = pd.DataFrame(rows).merge(charted[["shot_id"] + ["p_" + c for c in ZONES6]], on="shot_id", how="left")
    for s in SIDES:
        d["charted_" + s] = d["p_" + s + "-kitchen"] + d["p_" + s + "-deep"]
    keep = d.next_loc_x.notna() & d.charted_left.notna()
    print(f"dropped {int((~keep).sum())} shots with no next hit or no charted prediction; {int(keep.sum())} left, "
          f"{int(d[keep].pose_found.fillna(0).sum())} with pose at contact")
    d = d[keep].reset_index(drop=True)
    d["y"] = third(d.next_loc_x.to_numpy())
    return d


def lr(C):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, max_iter=2000))


def score(y, p):
    p = np.clip(p, 1e-6, 1)
    p = p / p.sum(1, keepdims=True)
    return dict(accuracy=accuracy_score(y, p.argmax(1)),
                macro_f1=f1_score(y, p.argmax(1), average="macro", labels=[0, 1, 2], zero_division=0),
                log_loss=log_loss(y, p, labels=[0, 1, 2]))


def predict_all(tr, te, d, cols, a):
    """Probabilities on te for each model, trained on tr."""
    y = d.y.to_numpy()
    out = {"majority": np.tile(np.bincount(y[tr], minlength=3) / tr.sum(), (te.sum(), 1)),
           "charted model": d.loc[te, ["charted_" + s for s in SIDES]].to_numpy()}
    logc = np.log(np.clip(d[["charted_" + s for s in SIDES]].to_numpy(), 1e-4, 1))
    for name, X in (("pose only", d[cols].to_numpy()), ("charted + pose", np.hstack([logc, d[cols].to_numpy()]))):
        mdl = lr(a.C).fit(X[tr], y[tr])
        p = np.zeros((te.sum(), 3))
        p[:, mdl.classes_] = mdl.predict_proba(X[te])
        out[name] = p
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", default=str(Path.home() / "Downloads" / "zone_handoff_v4.zip"))
    ap.add_argument("--pkl", default=str(REPO / "pkl"))
    ap.add_argument("--charted", default=str(REPO / "outputs" / "zone_model" / "our_games_predictions.csv"))
    ap.add_argument("--out-dir", default=str(REPO / "outputs" / "zone_pose_model"))
    ap.add_argument("--max-dt", type=float, default=0.1, help="max s between contact and the nearest pose frame")
    ap.add_argument("--min-conf", type=float, default=0.3, help="keypoints below this confidence are ignored")
    ap.add_argument("--C", type=float, default=0.3, help="logistic regression inverse regularisation")
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    d = load(a)
    cols = [c for c in d.columns if c.split("_")[0] in ("sh", "hip", "twist", "lwr", "rwr", "lel", "rel", "nose", "swing")]
    cols += ["pose_x", "pose_net_dist", "hitter_near", "pose_found"]
    y, groups = d.y.to_numpy(), d.rally.to_numpy()
    print("target counts: " + ", ".join(f"{s} {n}" for s, n in zip(SIDES, np.bincount(y, minlength=3))))

    # repeated grouped CV
    rows, oof_last = [], None
    for seed in range(a.seeds):
        oof = {}
        for tr_i, te_i in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(d, y, groups):
            tr, te = np.zeros(len(d), bool), np.zeros(len(d), bool)
            tr[tr_i], te[te_i] = True, True
            for name, p in predict_all(tr, te, d, cols, a).items():
                oof.setdefault(name, np.zeros((len(d), 3)))[te] = p
        for name, p in oof.items():
            for sub, m in (("all", np.ones(len(d), bool)), ("G35", (d.game_id == "G35").to_numpy()),
                           ("G22", (d.game_id == "G22").to_numpy())):
                rows.append(dict(seed=seed, model=name, games=sub, n=int(m.sum()), **score(y[m], p[m])))
        oof_last = oof
    R = pd.DataFrame(rows)
    res = R.groupby(["games", "model"], sort=False).agg(
        n=("n", "first"), accuracy=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
        macro_f1=("macro_f1", "mean"), log_loss=("log_loss", "mean")).round(3).reset_index()
    res.to_csv(out / "results.csv", index=False)

    # paired comparison on the same shots: charted + pose vs charted alone (last seed's out-of-fold predictions)
    c_ok = oof_last["charted model"].argmax(1) == y
    b_ok = oof_last["charted + pose"].argmax(1) == y
    p_ok = oof_last["pose only"].argmax(1) == y

    # train on one game, test on the other
    cg = []
    for tr_g, te_g in (("G35", "G22"), ("G22", "G35")):
        tr, te = (d.game_id == tr_g).to_numpy(), (d.game_id == te_g).to_numpy()
        for name, p in predict_all(tr, te, d, cols, a).items():
            cg.append(dict(train=tr_g, test=te_g, model=name, n=int(te.sum()), **score(y[te], p)))
    cg = pd.DataFrame(cg).round(3)
    cg.to_csv(out / "cross_game.csv", index=False)

    full = lr(a.C).fit(d[cols].to_numpy(), y)
    coef = pd.DataFrame(full[-1].coef_.T, index=cols, columns=["coef_" + s for s in SIDES]).round(3)
    coef["abs_mean"] = coef.abs().mean(1).round(3)
    coef.sort_values("abs_mean", ascending=False).to_csv(out / "coefficients.csv")
    d.assign(true_side=[SIDES[i] for i in y],
             **{"oof_" + n.replace(" ", "_").replace("+", "plus"): [SIDES[i] for i in p.argmax(1)] for n, p in oof_last.items()}
             ).to_csv(out / "shots.csv", index=False)

    pd.set_option("display.width", 160)
    print(f"\nCROSS-VALIDATED (5-fold by rally, mean over {a.seeds} seeds)\n" + res.to_string(index=False))
    print(f"\nsame shots, last seed: charted right {c_ok.sum()}, charted+pose right {b_ok.sum()}, pose-only right {p_ok.sum()}"
          f" of {len(d)}; charted+pose fixes {int((b_ok & ~c_ok).sum())}, breaks {int((c_ok & ~b_ok).sum())}")
    print("\nTRAIN ON ONE GAME, TEST ON THE OTHER\n" + cg.to_string(index=False))
    print("\nstrongest pose features (pose-only model on all shots)\n"
          + coef.sort_values("abs_mean", ascending=False).head(8).to_string())
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
