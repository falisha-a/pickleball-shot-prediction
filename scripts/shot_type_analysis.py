#!/usr/bin/env python3
"""Robustness analyses for the shot-type model (pose v2 features, 'other' excluded). Runs at low priority.

  perm    permutation test: shuffle labels (within shot 3 and within shots 4+, so each stays a 2-class problem), rerun the
          same leave-one-rally-out pipeline, and ask how often a shuffled run scores >= the real macro F1.
          One set of shuffles scores both subsets. p = (1 + #shuffled >= real) / (1 + N).
  curve   learning curve: for each held-out rally, train on a random 25/50/75/100% of the other rallies (20 random
          subsets for <100%), score macro F1 on shot 3 and shots 4+.
  early   how-early sweep: sequences cut k frames before contact for k = 0, 2, ..., up to what the saved window allows,
          500 bootstrap reps over rallies, pose-only and pose + context.
All models here use a lighter RF (100 trees, 1 job) than shot_type_model.py so it stays cheap next to the pose run.
Outputs: outputs/analysis/*.csv and figures in outputs/presentation/.
"""
import argparse, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import shot_type_model as S
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUTA = REPO / "outputs" / "analysis"; OUTA.mkdir(parents=True, exist_ok=True)
FIG = REPO / "outputs" / "presentation"; FIG.mkdir(parents=True, exist_ok=True)
CLASSES = ["drive", "drop", "dink", "speed-up"]
SUBS = {"shot 3 (drop vs drive)": lambda d: (d.shot_nbr == 3).to_numpy(), "shots 4+ (dink vs speed-up)": lambda d: (d.shot_nbr >= 4).to_numpy()}


def mk_lr():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))


def mk_rf():
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(100, min_samples_leaf=2, class_weight="balanced", random_state=0, n_jobs=1))


MODELS = {"pose LR": (mk_lr, "pose"), "pose RF": (mk_rf, "pose"), "pose+ctx RF": (mk_rf, "both")}


def f1(y, p):
    return f1_score(y, p, labels=[c for c in CLASSES if (y == c).any()], average="macro", zero_division=0)


def load(ks):
    S.FEATS = S.FEATS_V2
    df = S.load_shots([str(REPO / "outputs" / "shot_pose_final")], str(REPO / "pkl"))
    df = df[df.cls.isin(CLASSES) & (df.shot_nbr >= 3)].reset_index(drop=True)
    for k in ks:
        df[f"f{k}"] = [S.pose_features(r.t, r.kp, r.contact, k, r.near, r.hand, r.box, v2=True) for r in df.itertuples()]
    return df


def X_of(df, k, kind):
    ok = df[f"f{k}"].notna().to_numpy()
    P = np.array([[f[c] if f is not None else np.nan for c in S.FEATS_V2] for f in df[f"f{k}"]], float)
    return (P if kind == "pose" else np.column_stack([P, S.context_matrix(df)])), ok


def loro(make, X, y, g, train_frac=1.0, rng=None):
    pred = np.empty(len(y), dtype=object)
    for r in np.unique(g):
        te = g == r
        tr = np.flatnonzero(~te)
        if train_frac < 1.0:                                    # random subset of the other rallies
            rs = np.unique(g[tr]); keep = rng.choice(rs, max(2, int(round(train_frac * len(rs)))), replace=False)
            tr = tr[np.isin(g[tr], keep)]
        m = make(); m.fit(X[tr], y[tr]); pred[te] = m.predict(X[te])
    return pred


# ----------------------------------------------------------------------------- 1. permutation test
def perm_test(df, N, seed=0):
    rng = np.random.default_rng(seed); y = df.cls.to_numpy(); g = df.rally.to_numpy()
    strata = [m(df) for m in SUBS.values()]
    out = []
    for name in ("pose LR", "pose RF"):
        make, kind = MODELS[name]; X, _ = X_of(df, 0, kind)
        real = loro(make, X, y, g); r = [f1(y[m], real[m]) for m in strata]
        null = np.zeros((N, 2)); t0 = time.time()
        for i in range(N):
            yp = y.copy()
            for m in strata:
                yp[m] = rng.permutation(y[m])
            pr = loro(make, X, yp, g)
            null[i] = [f1(yp[m], pr[m]) for m in strata]      # scored against the shuffled labels, same pipeline
            if i == 4:
                print(f"  {name}: {(time.time() - t0) / 5:.1f}s per shuffle -> ~{N * (time.time() - t0) / 5 / 60:.0f} min", flush=True)
        for j, sname in enumerate(SUBS):
            p = (1 + (null[:, j] >= r[j]).sum()) / (1 + N)
            out.append(dict(model=name, subset=sname, n=int(strata[j].sum()), real_f1=round(r[j], 3), null_mean=round(null[:, j].mean(), 3),
                            null_95th=round(float(np.quantile(null[:, j], 0.95)), 3), p_value=round(p, 4), shuffles=N))
            fig, ax = plt.subplots(figsize=(5.4, 3.6)); ax.hist(null[:, j], bins=30, color="#9ab", edgecolor="w")
            ax.axvline(r[j], color="crimson", lw=2, label=f"real {r[j]:.2f}  (p = {p:.3f})")
            ax.set_xlabel("macro F1 with shuffled labels"); ax.set_ylabel("count"); ax.legend(fontsize=8)
            ax.set_title(f"{name}, {sname}: {N} label shuffles", fontsize=9); fig.tight_layout()
            fig.savefig(FIG / f"permutation_{name.replace(' ', '_')}_{'shot3' if j == 0 else 'shots4plus'}.png", dpi=160); plt.close(fig)
    pd.DataFrame(out).to_csv(OUTA / "permutation.csv", index=False); print(pd.DataFrame(out).to_string(index=False))


# ----------------------------------------------------------------------------- 2. learning curve
def learning_curve(df, reps=20):
    y = df.cls.to_numpy(); g = df.rally.to_numpy(); strata = [m(df) for m in SUBS.values()]; rows = []
    for name in ("pose RF", "pose LR"):
        make, kind = MODELS[name]; X, _ = X_of(df, 0, kind)
        for frac in (0.25, 0.5, 0.75, 1.0):
            sc = []
            for rep in range(1 if frac == 1.0 else reps):
                p = loro(make, X, y, g, frac, np.random.default_rng(1000 + rep)); sc.append([f1(y[m], p[m]) for m in strata])
            sc = np.array(sc)
            for j, sname in enumerate(SUBS):
                rows.append(dict(model=name, subset=sname, frac=frac, f1_mean=sc[:, j].mean(), f1_std=sc[:, j].std(), reps=len(sc)))
            print(name, frac, sc.mean(0).round(3), flush=True)
    R = pd.DataFrame(rows); R.to_csv(OUTA / "learning_curve.csv", index=False)
    nr = len(np.unique(g)); fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for a_, sname in zip(ax, SUBS):
        for name in ("pose RF", "pose LR"):
            r = R[(R.model == name) & (R.subset == sname)]
            a_.errorbar(r.frac * nr, r.f1_mean, yerr=r.f1_std, marker="o", capsize=3, label=name)
        a_.set_title(sname, fontsize=10); a_.set_xlabel(f"training rallies (of {nr - 1} available per fold)"); a_.grid(alpha=.3)
    ax[0].set_ylabel("macro F1 (mean ± std over 20 random subsets)"); ax[0].legend(fontsize=8); ax[0].set_ylim(0.2, 0.9)
    fig.tight_layout(); fig.savefig(FIG / "learning_curve.png", dpi=160); plt.close(fig)


# ----------------------------------------------------------------------------- 3. how-early sweep
def early(df_all, B=500):
    ks = list(range(0, 31, 2))
    y = df_all.cls.to_numpy(); g = df_all.rally.to_numpy(); strata = [m(df_all) for m in SUBS.values()]
    rng = np.random.default_rng(0); rows = []
    for name in ("pose RF", "pose+ctx RF"):
        make, kind = MODELS[name]
        for k in ks:
            X, ok = X_of(df_all, k, kind)
            if ok.sum() < 40:
                print(f"k={k}: only {ok.sum()} shots have features (saved window too short) - skipped"); continue
            yy, gg = y[ok], g[ok]
            p = loro(make, X[ok], yy, gg)
            idx = {r: np.flatnonzero(gg == r) for r in np.unique(gg)}; keys = list(idx)
            for j, (sname, sm) in enumerate(zip(SUBS, strata)):
                m = sm[ok]; yo, po, go = yy[m], p[m], gg[m]
                if len(yo) < 10:
                    continue
                bi = {r: np.flatnonzero(go == r) for r in np.unique(go)}; bk = list(bi); vals = []
                for _ in range(B):
                    ii = np.concatenate([bi[bk[t]] for t in rng.integers(0, len(bk), len(bk))]); vals.append(f1(yo[ii], po[ii]))
                rows.append(dict(model=name, subset=sname, k=k, n=int(m.sum()), n_rallies=int(len(bk)), macro_f1=f1(yo, po),
                                 boot_std=float(np.std(vals)), small_n=bool(m.sum() < 30)))
            print(name, "k", k, "n", int(ok.sum()), flush=True)
    R = pd.DataFrame(rows); R.to_csv(OUTA / "how_early_sweep.csv", index=False)
    for sname, tag in zip(SUBS, ("shot3", "shots4plus")):
        fig, ax = plt.subplots(figsize=(6.6, 4.2))
        for name in ("pose RF", "pose+ctx RF"):
            r = R[(R.model == name) & (R.subset == sname)].sort_values("k")
            ax.errorbar(r.k, r.macro_f1, yerr=r.boot_std, marker="o", ms=4, capsize=2, label=name)
        ax.set_xlabel("frames before contact where the sequence ends (k)   (15 frames = 0.5 s)"); ax.set_ylabel("macro F1")
        ax.set_ylim(0, 1); ax.grid(alpha=.3); ax.legend(fontsize=8)
        ax.set_title(f"How early sweep: {sname}\nbars = bootstrap std over rallies ({B} reps)", fontsize=9); fig.tight_layout()
        fig.savefig(FIG / f"how_early_sweep_{tag}.png", dpi=160); plt.close(fig)


# ----------------------------------------------------------------------------- 4. feature ablation + leave-one-player-out
def ablate(df, B=300):
    """Shot-3 (and shots 4+) macro F1, leave-one-rally-out, k=0, as features are added; plus leave-one-player-out on the final set."""
    y = df.cls.to_numpy(); g = df.rally.to_numpy(); strata = [m(df) for m in SUBS.values()]
    old = [S.pose_features(r.t, r.kp, r.contact, 0, r.near, None, r.box, v2=False) for r in df.itertuples()]   # faster-wrist guess
    new = [S.pose_features(r.t, r.kp, r.contact, 0, r.near, r.hand, r.box, v2=True) for r in df.itertuples()]  # dom_hand from player.csv
    def mat(F, cols):
        return np.array([[f[c] if f is not None else np.nan for c in cols] for f in F], float)
    stages = [("old features", mat(old, S.FEATS_V1)), ("+ dominant hand", mat(new, S.FEATS_V1)),
              ("+ wrist path (final v2)", mat(new, S.FEATS_V2)), ("+ court position (not used)", mat(new, S.FEATS_V2POS))]
    rng = np.random.default_rng(0); rows = []
    for name in ("pose LR", "pose RF"):
        make = MODELS[name][0]
        for stage, X in stages:
            p = loro(make, X, y, g)
            for j, sname in enumerate(SUBS):
                m = strata[j]; yo, po, go = y[m], p[m], g[m]
                bi = {r: np.flatnonzero(go == r) for r in np.unique(go)}; bk = list(bi)
                vals = [f1(yo[ii], po[ii]) for ii in (np.concatenate([bi[bk[t]] for t in rng.integers(0, len(bk), len(bk))]) for _ in range(B))]
                rows.append(dict(model=name, subset=sname, stage=stage, n=int(m.sum()), macro_f1=f1(yo, po), boot_std=float(np.std(vals)),
                                 accuracy=float((yo == po).mean())))
            print(name, stage, [round(r["macro_f1"], 3) for r in rows[-2:]], flush=True)
    R = pd.DataFrame(rows); R.to_csv(OUTA / "feature_ablation.csv", index=False)
    # leave-one-player-out (final v2 features): every shot by the held-out player is predicted by a model that never saw that player
    # player_id is missing for most shots 4+ (and only 4 players have a shot 3), so this is shot 3 only, rows with a known player
    X = stages[2][1]; known = df.player.notna().to_numpy(); m3 = strata[0] & known; pl = df.player.to_numpy(); rows = []
    for name in ("pose LR", "pose RF"):
        make = MODELS[name][0]; p = loro(make, X[m3], y[m3], pl[m3])
        rows.append(dict(model=name, subset="shot 3 (drop vs drive)", n=int(m3.sum()), n_players=int(len(np.unique(pl[m3]))),
                         macro_f1=f1(y[m3], p), accuracy=float((y[m3] == p).mean())))
    L = pd.DataFrame(rows); L.to_csv(OUTA / "leave_one_player_out.csv", index=False); print(L.to_string(index=False))
    return R


if __name__ == "__main__":
    os.nice(15)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="+", choices=["perm", "curve", "early", "ablate"]); ap.add_argument("--shuffles", type=int, default=1000)
    a = ap.parse_args()
    ks = list(range(0, 31, 2)) if "early" in a.what else [0]
    df = load(ks); print(f"{len(df)} shots, {df.rally.nunique()} rallies", flush=True)
    if "ablate" in a.what: ablate(df)
    if "perm" in a.what: perm_test(df, a.shuffles)
    if "curve" in a.what: learning_curve(df)
    if "early" in a.what: early(df)
