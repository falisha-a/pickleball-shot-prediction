#!/usr/bin/env python3
"""Paper evaluation of the shot-type model with a proper split, error bars, permutation test, how-early sweep and
leave-one-player-out. Reuses the feature code in shot_type_model.py (unchanged).

    python scripts/paper_eval.py --runs outputs/shot_pose_final outputs/paper/_runs/primary --out outputs/paper/eval/primary

SPLIT      train = --train games (G4, G6), val = --val (G22), test = --test (G35). Hyper-parameters are chosen on the val
           games only (macro F1, k=0), then each model is fitted on the train games and scored on the test games once.
           Val is not added to the training data for the test score.
ERROR BARS 95% percentile interval from 1000 bootstrap resamples of whole rallies.
PERMUTATION  1000 shuffles of the TRAIN labels (the model is refitted each time), scored on the same val / test shots;
           p = (1 + #{shuffled macro F1 >= observed}) / 1001. Tests whether the pose carries label information.
HOW EARLY  k = 0, 5, 10, 15 frames before contact.
LOPO       leave-one-player-out on shot-3 shots of all games with pose (needs > 4 players)."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shot_type_model as ST

REPO = ST.REPO
B = 1000


def f1_fast(y, p, classes):
    f = []
    for c in classes:
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def boot_ci(y, p, groups, classes, B=B, seed=0):
    rng = np.random.default_rng(seed)
    keys = np.unique(groups); idx = [np.flatnonzero(groups == g) for g in keys]
    v = []
    for _ in range(B):
        ii = np.concatenate([idx[j] for j in rng.integers(0, len(idx), len(idx))])
        present = [c for c in classes if (y[ii] == c).any()]
        v.append(f1_fast(y[ii], p[ii], present))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def models(h):
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    lr = lambda C: (lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                          LogisticRegression(max_iter=3000, class_weight="balanced", C=C)))
    rf = lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(
        200, min_samples_leaf=h["rf_leaf"], max_depth=h["rf_depth"], class_weight="balanced", random_state=0, n_jobs=4))
    return {"majority": (lambda: DummyClassifier(strategy="most_frequent"), "ctx"),
            "context only": (lr(h["ctx_C"]), "ctx"), "pose LR": (lr(h["lr_C"]), "pose"), "pose RF": (rf, "pose")}


def inputs(df, k):
    P = np.array([[f[c] for c in ST.FEATS] for f in df[f"f{k}"]], float)
    return {"ctx": ST.context_matrix(df), "pose": P}


def build(runs, pkl, splits, ks):
    df = ST.load_shots(runs, pkl)
    df = df[df.cls.notna()].reset_index(drop=True)
    ST.FEATS = ST.FEATS_V2
    for k in ks:
        df[f"f{k}"] = [ST.pose_features(r.t, r.kp, r.contact, k, r.near, r.hand, r.box, v2=True) for r in df.itertuples()]
    df = df[df[[f"f{k}" for k in ks]].apply(lambda c: c.notna()).all(axis=1)].reset_index(drop=True)
    df["split"] = df.game.map(lambda g: next((s for s, gs in splits.items() if g in gs), "unused"))
    return df[df.split != "unused"].reset_index(drop=True)


def macro(y, p, classes):
    return f1_fast(y, p, [c for c in classes if (y == c).any()])


def fit_predict(make, X, y, tr, te):
    est = make(); est.fit(X[tr], y[tr]); return est.predict(X[te])


def choose(df, classes, grid_log):
    """Pick hyper-parameters on the val games only (macro F1 on rally shots 3+, k=0)."""
    y = df.cls.to_numpy(); tr = (df.split == "train").to_numpy(); va = (df.split == "val").to_numpy()
    h = dict(rf_leaf=2, rf_depth=None, lr_C=1.0, ctx_C=1.0)
    if va.sum() < 20:
        grid_log.append("val has < 20 shots: defaults kept")
        return h
    X = inputs(df, 0)
    best = {}
    for name, key, grid in (("pose RF", ("rf_leaf", "rf_depth"), [(l, d) for l in (1, 2, 5) for d in (None, 6)]),
                            ("pose LR", ("lr_C",), [(c,) for c in (0.01, 0.1, 1.0, 10.0)]),
                            ("context only", ("ctx_C",), [(c,) for c in (0.01, 0.1, 1.0, 10.0)])):
        scores = []
        for g in grid:
            hh = dict(h); hh.update(dict(zip(key, g)))
            make, inp = models(hh)[name]
            p = fit_predict(make, X[inp], y, tr, va)
            scores.append(macro(y[va], p, classes))
            grid_log.append(f"{name} {dict(zip(key, g))}: val macro F1 {scores[-1]:.3f}")
        b = int(np.argmax(scores)); h.update(dict(zip(key, grid[b])))
    return h


def run(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ks = [0, 5, 10, 15]
    splits = {"train": args.train, "val": args.val, "test": args.test}
    df = build(args.runs, args.pkl, splits, ks)
    print(df.groupby("split").game.value_counts().to_string())
    summary, rows, perm = {"games": {s: sorted(df[df.split == s].game.unique()) for s in splits}}, [], {}
    classes_sets = {"4class": [c for c in ST.MAIN if c != ST.OTHER], "5class": list(ST.MAIN)}
    for cname, classes in classes_sets.items():
        d = df[df.cls.isin(classes) & (df.shot_nbr >= 3)].reset_index(drop=True)
        y = d.cls.to_numpy(); tr = (d.split == "train").to_numpy()
        grid_log = []
        h = choose(d, classes, grid_log)
        (out / f"grid_{cname}.txt").write_text("\n".join(grid_log) + f"\nchosen: {h}\n")
        summary[f"chosen_{cname}"] = h
        summary[f"n_{cname}"] = {s: int((d.split == s).sum()) for s in splits}
        summary[f"per_game_{cname}"] = d.game.value_counts().to_dict()
        summary["per_game_kept_with_class_and_features"] = df.game.value_counts().to_dict()
        summary[f"n_rallies_{cname}"] = {s: int(d[d.split == s].rally.nunique()) for s in splits}
        subsets = {"all": np.ones(len(d), bool), "shot 3": (d.shot_nbr == 3).to_numpy(), "shots 4+": (d.shot_nbr >= 4).to_numpy()}
        for k in ks:
            X = inputs(d, k)
            for mname, (make, inp) in models(h).items():
                Xi = X[inp]
                preds = {}
                te_any = ~tr
                est = make(); est.fit(Xi[tr], y[tr]); allp = np.empty(len(d), dtype=object); allp[~tr] = est.predict(Xi[~tr])
                for ev in ("val", "test"):
                    m = (d.split == ev).to_numpy()
                    if m.any(): preds[ev] = (allp, m)
                if k == 0:                                         # within the train games: leave-one-rally-out
                    lp = np.empty(len(d), dtype=object)
                    gi = d.rally.to_numpy()
                    idx = np.flatnonzero(tr)
                    for g in np.unique(gi[idx]):
                        tm = tr & (gi == g)
                        e = make(); e.fit(Xi[tr & ~tm], y[tr & ~tm]); lp[tm] = e.predict(Xi[tm])
                    preds["within train (LORO)"] = (lp, tr)
                for ev, (p, m) in preds.items():
                    for sname, sm in subsets.items():
                        mm = m & sm
                        if mm.sum() < 5: continue
                        present = [c for c in classes if (y[mm] == c).any()]
                        f1 = f1_fast(y[mm], p[mm], present)
                        lo, hi = boot_ci(y[mm], p[mm], d.rally.to_numpy()[mm], classes)
                        rows.append(dict(classes=cname, eval=ev, subset=sname, model=mname, k=k, n=int(mm.sum()),
                                         n_rallies=int(d.rally[mm].nunique()), macro_f1=round(f1, 3), ci_lo=round(lo, 3),
                                         ci_hi=round(hi, 3), accuracy=round(float(np.mean(y[mm] == p[mm])), 3)))
            print(cname, "k", k, "done", flush=True)
        # permutation test: shuffle the TRAIN labels, refit pose RF, score the same eval shots (k=0, all rally 3+)
        X = inputs(d, 0)["pose"]; rng = np.random.default_rng(0)
        make = models(h)["pose RF"][0]
        for ev in ("val", "test"):
            m = (d.split == ev).to_numpy()
            if not m.any() or m.sum() < 10: continue
            obs = next(r["macro_f1"] for r in rows if r["classes"] == cname and r["eval"] == ev and r["subset"] == "all"
                       and r["model"] == "pose RF" and r["k"] == 0)
            null = []
            t0 = time.time()
            for _ in range(args.perms):
                ys = y.copy(); ys[tr] = rng.permutation(y[tr])
                e = make(); e.fit(X[tr], ys[tr]); null.append(macro(y[m], e.predict(X[m]), classes))
            null = np.array(null)
            perm[f"{cname}/{ev}"] = dict(observed=obs, null_mean=round(float(null.mean()), 3), null_95=round(float(np.percentile(null, 95)), 3),
                                         p=round(float((1 + np.sum(null >= obs - 1e-9)) / (len(null) + 1)), 4), shuffles=int(len(null)),
                                         minutes=round((time.time() - t0) / 60, 1))
            print(cname, ev, perm[f"{cname}/{ev}"], flush=True)
    R = pd.DataFrame(rows); R.to_csv(out / "results.csv", index=False)
    summary["permutation"] = perm
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    # --- leave-one-player-out, shot 3, all games with pose, 4-class and settings chosen above
    d = df[df.cls.isin(classes_sets["4class"]) & (df.shot_nbr == 3)].reset_index(drop=True)
    h = summary["chosen_4class"]
    pl = d.groupby("player").size()
    lopo = {"players_with_shot3": int(len(pl)), "n_shots": int(len(d))}
    if len(pl) > 4:
        y = d.cls.to_numpy(); X = inputs(d, 0); P = d.player.to_numpy(); res = {}
        for mname, (make, inp) in models(h).items():
            p = np.empty(len(d), dtype=object)
            for q in np.unique(P):
                te = P == q
                if (~te).sum() < 5 or len(set(y[~te])) < 2 and mname != "majority":
                    p[te] = pd.Series(y[~te]).mode().iloc[0]; continue
                p[te] = fit_predict(make, X[inp], y, ~te, te)
            present = [c for c in classes_sets["4class"] if (y == c).any()]
            lo, hi = boot_ci(y, p, P, classes_sets["4class"])
            res[mname] = dict(macro_f1=round(macro(y, p, classes_sets["4class"]), 3), ci_lo=round(lo, 3), ci_hi=round(hi, 3),
                              accuracy=round(float(np.mean(y == p)), 3))
        lopo["results"] = res; lopo["classes"] = pd.Series(d.cls).value_counts().to_dict()
        lopo["games"] = sorted(d.game.unique())
    else:
        lopo["skipped"] = "4 or fewer players with a third shot"
    (out / "lopo.json").write_text(json.dumps(lopo, indent=1))
    print("LOPO", json.dumps(lopo)[:600])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--pkl", default=str(REPO / "pkl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", nargs="+", default=["G4", "G6"])
    ap.add_argument("--val", nargs="*", default=["G22"])
    ap.add_argument("--test", nargs="*", default=["G35"])
    ap.add_argument("--perms", type=int, default=1000)
    run(ap.parse_args())
