#!/usr/bin/env python3
"""
train_hit_model.py: learn to tell paddle hits from other sounds, using the
contacts you labelled with tap_label.py.

For every labelled rally, all pops from 4 s before its first contact to 2 s
after its last are collected (so pre-serve bounces are in there as examples of
what is NOT a hit). A pop is a hit if it is the closest pop to a labelled
contact, within --tol seconds. Rallies where you skipped a shot are left out,
since the hidden shot's pop would wrongly count as "not a hit".

  python train_hit_model.py                     # every game in labels/
  python train_hit_model.py --games G6 G4

It reports how well the model does on data it wasn't trained on (whole games
held out if there are 2 or more games, otherwise whole rallies), then trains
on everything and saves models/hit_model.joblib. Use it with
  python fill_timestamps.py ... --hit-model models/hit_model.joblib

Features are cached in features/<game>.csv; delete the file (or pass
--refresh) after adding labels in new places or running extract_pose.py.
Video for each game: games.csv local_file / file_start_sec (tap_label.py fills them).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import fill_timestamps as FT
import hit_features as HF


def regions(lab, rally_size):
    """Labelled stretches (YouTube s) and their contacts, one per clean rally.
    A rally labelled only part way ends 0.4 s after its last label, so its
    unlabelled shots don't count as 'not a hit'."""
    out = []
    for rn, r in lab.groupby("rally_nbr"):
        if (r.method == "skip").any():
            continue
        c = np.sort(r.contact_sec.dropna().to_numpy(float))
        if not len(c):
            continue
        first = 1 in set(r.shot_nbr.astype(int))
        complete = r.shot_nbr.astype(int).max() >= rally_size.get(rn, 0)
        out.append((rn, c[0] - (4.0 if first else 0.4), c[-1] + (2.0 if complete else 0.4), c))
    return out


def game_table(gid, games, shots, labels_dir, feat_dir, tol, refresh):
    lab_path = Path(labels_dir) / f"{gid}_taps.csv"
    lab = pd.read_csv(lab_path)
    regs = regions(lab, shots[shots.game_id == gid].groupby("rally_nbr").shot_nbr.max().to_dict())
    if not regs:
        print(f"  {gid}: no complete labelled rallies, skipped")
        return None
    row = games[games.game_id == gid].iloc[0]
    video = row.local_file
    if FT.blank(video) or not Path(video).exists():
        print(f"  {gid}: video not found (games.csv local_file = {video}), skipped")
        return None
    fs = FT.num(row.file_start_sec, 0.0)
    t0, t1 = min(r[1] for r in regs), max(r[2] for r in regs)
    cache = Path(feat_dir) / f"{gid}.csv"
    pose_p = HF.POSE_DIR / f"{gid}.npz"
    stale = (not cache.exists() or refresh
             or (pose_p.exists() and pose_p.stat().st_mtime > cache.stat().st_mtime))
    if not stale:
        f = pd.read_csv(cache)
        stale = f.t.min() > t0 + 1 or f.t.max() < t1 - 1
    if stale:
        print(f"  {gid}: computing features {t0:.0f}-{t1:.0f}s of {video}"
              f"{' (with pose)' if pose_p.exists() else ' (no pose file)'} ...")
        f = HF.compute_features(video, fs, t0, t1, gid)
        cache.parent.mkdir(exist_ok=True)
        f.to_csv(cache, index=False)
    # label
    f = f.copy()
    f["game_id"], f["rally"], f["hit"] = gid, -1, 0
    tt = f.t.to_numpy()
    n_found = n_contacts = 0
    for rn, a, b, c in regs:
        m = (tt >= a) & (tt <= b)
        f.loc[m, "rally"] = rn
        for x in c:
            n_contacts += 1
            j = np.argmin(np.abs(tt - x)) if len(tt) else None
            if j is not None and abs(tt[j] - x) <= tol:
                f.iloc[j, f.columns.get_loc("hit")] = 1
                n_found += 1
    f = f[f.rally >= 0]
    print(f"  {gid}: {len(regs)} rallies, {n_contacts} contacts ({n_found} have a pop within {tol}s), "
          f"{len(f)} pops")
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", nargs="+", help="default: every labels/<game>_taps.csv")
    ap.add_argument("--labels-dir", default="labels")
    ap.add_argument("--features-dir", default="features")
    ap.add_argument("--games-csv", default="games.csv")
    ap.add_argument("--shots-csv", default="shots.csv")
    ap.add_argument("--tol", type=float, default=0.10, help="s between a contact and its pop")
    ap.add_argument("--refresh", action="store_true", help="recompute cached features")
    ap.add_argument("--out", default="models/hit_model.joblib")
    a = ap.parse_args()

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
    import joblib

    games = pd.read_csv(a.games_csv)
    shots = pd.read_csv(a.shots_csv)
    gids = a.games or sorted(p.name[:-len("_taps.csv")] for p in Path(a.labels_dir).glob("*_taps.csv"))
    if not gids:
        sys.exit(f"No labels in {a.labels_dir}/. Label some rallies with tap_label.py first.")
    print("Collecting pops ...")
    tabs = [x for x in (game_table(g, games, shots, a.labels_dir, a.features_dir, a.tol, a.refresh) for g in gids)
            if x is not None]
    if not tabs:
        sys.exit("Nothing to train on.")
    d = pd.concat(tabs, ignore_index=True)
    feats = [c for c in d.columns if c not in ("t", "game_id", "rally", "hit")]
    X, y = d[feats].to_numpy(float), d.hit.to_numpy()
    if y.sum() < 20:
        sys.exit(f"Only {y.sum()} labelled hits; label a few more rallies (aim for 300+).")
    print(f"\n{len(d)} pops, {y.sum()} hits ({y.mean():.1%}), {len(feats)} features")

    def make():
        return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                              l2_regularization=1.0, class_weight="balanced",
                                              random_state=0)

    # held-out evaluation
    if d.game_id.nunique() >= 2:
        groups, how = d.game_id.to_numpy(), "leaving out one game at a time"
    else:
        groups, how = (d.game_id + "_" + d.rally.astype(str)).to_numpy(), "leaving out whole rallies"
    ug = np.unique(groups)
    k = min(5, len(ug)) if d.game_id.nunique() < 2 else len(ug)
    rng = np.random.default_rng(0)
    fold_of = dict(zip(ug, rng.permutation(len(ug)) % k))
    fold = np.array([fold_of[x] for x in groups])
    oof = np.zeros(len(d))
    for i in range(k):
        tr, te = fold != i, fold == i
        if y[tr].sum() == 0 or te.sum() == 0:
            continue
        oof[te] = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    pred = oof >= 0.5
    print(f"Held-out results ({how}, {k} folds):")
    print(f"  average precision {average_precision_score(y, oof):.3f}   ROC AUC {roc_auc_score(y, oof):.3f}")
    print(f"  at p >= 0.5: {recall_score(y, pred):.1%} of hits found, "
          f"{precision_score(y, pred, zero_division=0):.1%} of flagged pops are hits")
    loud = d.strength.to_numpy()
    print(f"  (loudness alone: average precision {average_precision_score(y, loud):.3f})")
    for gid, gd in d.assign(p=oof).groupby("game_id"):
        print(f"  {gid}: average precision {average_precision_score(gd.hit, gd.p):.3f}")

    # final model on everything
    m = make().fit(X, y)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": m, "features": feats, "tol": a.tol, "games": sorted(d.game_id.unique())}, out)
    d.assign(p_heldout=oof).to_csv(Path(a.features_dir) / "training_pops.csv", index=False)
    print(f"\nSaved {out} (trained on {', '.join(sorted(d.game_id.unique()))}).")
    print(f"Per-pop held-out probabilities: {Path(a.features_dir) / 'training_pops.csv'}")


if __name__ == "__main__":
    main()
