#!/usr/bin/env python3
"""Paper figures -> outputs/paper/figs/ (never touches outputs/presentation/).
    python scripts/paper_figs.py --eval outputs/paper/eval/primary --manifests G4=... """
import argparse, json
from pathlib import Path
import cv2, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
COL = {"pose RF": "#1b6ca8", "pose LR": "#7fb3d5", "context only": "#e08a1e", "majority": "#8c8c8c"}


def fig_a(R, out, classes="4class", subset="all"):
    ev_names = [("within train (LORO)", "within G4/G6\n(leave-one-rally-out)"), ("val", "validation G22"), ("test", "test G35 (provisional)")]
    models = ["pose RF", "context only", "majority"]
    fig, ax = plt.subplots(figsize=(6.5, 3.2)); w = 0.26
    for j, m in enumerate(models):
        for i, (ev, lab) in enumerate(ev_names):
            r = R[(R.classes == classes) & (R["eval"] == ev) & (R.subset == subset) & (R.model == m) & (R.k == 0)]
            if r.empty: continue
            r = r.iloc[0]
            ax.bar(i + (j - 1) * w, r.macro_f1, w, color=COL[m], label=m if i == 0 else None,
                   yerr=[[r.macro_f1 - r.ci_lo], [r.ci_hi - r.macro_f1]], capsize=3, error_kw=dict(lw=1))
    ticks = []
    for ev, lab in ev_names:
        r = R[(R.classes == classes) & (R["eval"] == ev) & (R.subset == subset) & (R.model == "pose RF") & (R.k == 0)]
        ticks.append(f"{lab}\nn = {int(r.n.iloc[0])} shots, {int(r.n_rallies.iloc[0])} rallies" if len(r) else lab + "\nnot run")
    ax.set_xticks(range(3), ticks); ax.set_ylabel("macro F1 (shots 3+, 4 classes)"); ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="upper right", ncol=3); ax.grid(axis="y", alpha=.3)
    ax.set_title("Pose RF vs context-only and majority baselines; bars = 95% bootstrap CI over rallies")
    fig.tight_layout(); fig.savefig(out / "fig_a_split_comparison.png", dpi=300); plt.close(fig)


def fig_b(R, out, classes="4class", subset="all"):
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True)
    for ax, ev, ttl in zip(axs, ("val", "test"), ("validation G22", "test G35 (provisional)")):
        for m in ("pose RF", "pose LR", "context only", "majority"):
            r = R[(R.classes == classes) & (R["eval"] == ev) & (R.subset == subset) & (R.model == m)].sort_values("k")
            if r.empty: continue
            ax.plot(r.k, r.macro_f1, marker="o", ms=4, color=COL[m], label=m, ls="--" if m in ("majority", "context only") else "-")
            if m in ("pose RF", "pose LR"):
                ax.fill_between(r.k, r.ci_lo, r.ci_hi, color=COL[m], alpha=.15, lw=0)
        ax.set_title(ttl); ax.set_xticks([0, 5, 10, 15], ["0\n(contact)", "5\n(0.17 s)", "10\n(0.33 s)", "15\n(0.5 s)"])
        ax.set_xlabel("sequence ends k frames before contact"); ax.grid(alpha=.3); ax.set_ylim(0, 1)
    axs[0].set_ylabel("macro F1 (shots 3+, 4 classes)"); axs[1].legend(frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig(out / "fig_b_how_early.png", dpi=300); plt.close(fig)


def frames(game, t, offs, size=(640, 360), box=None):
    meta = json.loads((REPO / "data" / "games" / f"{game}.json").read_text())
    cap = cv2.VideoCapture(meta["video"]); fps = cap.get(5); tiles = []
    for o in offs:
        cap.set(1, int(round((t + o) * fps))); ok, f = cap.read()
        f = f if ok else np.zeros((1080, 1920, 3), np.uint8)
        if box:
            h, w = f.shape[:2]; f = f[int(box[1] * h):int(box[3] * h), int(box[0] * w):int(box[2] * w)]
        tiles.append(cv2.cvtColor(cv2.resize(f, size), cv2.COLOR_BGR2RGB))
    return tiles


def fig_c(out):
    sc = {g: pd.read_csv(REPO / "outputs" / "serve_check_v3" / f"serve_{g}.csv").set_index("rally_nbr").contact_sec for g in ("G35", "G22")}
    panels = [("G35", 18, "G35 rally 18: ball first visible at +0.4 s, server below the frame", (0.15, 0.0, 0.85, 0.5)),
              ("G35", 35, "G35 rally 35: no serve visible at the logged time", (0.15, 0.0, 0.85, 0.5)),
              ("G22", 9, "G22 rally 9: server only tosses the ball at about +0.8 s (logged time looks early)", (0.1, 0.1, 0.9, 1.0)),
              ("G22", 16, "G22 rally 16: logged time falls on a broadcast replay / close-up", (0.1, 0.1, 0.9, 1.0))]
    offs = (-0.3, 0.0, 0.4, 0.8)
    for name, sel in (("fig_c1_serve_check_g35.png", panels[:2]), ("fig_c2_serve_check_g22.png", panels[2:])):
        fig, axs = plt.subplots(len(sel), len(offs), figsize=(6.5, 2.05 * len(sel)))
        for r, (g, rn, ttl, box) in enumerate(sel):
            t = float(sc[g][rn])
            for c, im in enumerate(frames(g, t, offs, size=(800, 450), box=box)):
                ax = axs[r, c]; ax.imshow(im, aspect="auto"); ax.set_xticks([]); ax.set_yticks([])
                for s_ in ax.spines.values(): s_.set_visible(False)
                ax.set_title(f"{offs[c]:+.1f} s" + (" (logged)" if offs[c] == 0 else ""), fontsize=8, pad=2)
            axs[r, 0].text(0.0, 1.32, f"{ttl}  [t = {t:.2f} s]", transform=axs[r, 0].transAxes, ha="left", fontsize=8, fontweight="bold")
        fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.01, wspace=0.03, hspace=0.5)
        fig.savefig(out / name, dpi=300); plt.close(fig)


def fig_d(funnel, out):
    stages = ["logged shots", "with a usable time", "reached pose", "hitter found (kept)", "kept, in the 4-class task (shot 3+)"]
    games = list(funnel.index)
    fig, ax = plt.subplots(figsize=(6.5, 0.55 * len(games) * 1.7 + 1))
    h = 0.14; ys = np.arange(len(games))
    cols = ["#d0d0d0", "#a6c8e0", "#6aa4cc", "#2f7bb0", "#0b4f80"]
    for j, s in enumerate(stages):
        v = funnel[s].to_numpy()
        ax.barh(ys + (j - 2) * h, v, h * 0.92, color=cols[j], label=s)
        for y_, x_ in zip(ys, v): ax.text(x_ + 6, y_ + (j - 2) * h, str(int(x_)), va="center", fontsize=7)
    ax.set_yticks(ys, games); ax.invert_yaxis(); ax.set_xlabel("shots"); ax.set_xlim(0, funnel[stages[0]].max() * 1.1)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.12), ncol=2, fontsize=7.5); ax.set_title("Data funnel per game")
    fig.tight_layout(); fig.savefig(out / "fig_d_data_funnel.png", dpi=300); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--eval", required=True); ap.add_argument("--funnel", required=True)
    ap.add_argument("--out", default=str(REPO / "outputs" / "paper" / "figs"))
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R = pd.read_csv(Path(a.eval) / "results.csv")
    fig_a(R, out); fig_b(R, out); fig_c(out); fig_d(pd.read_csv(a.funnel, index_col=0), out)
    print("figures in", out)


if __name__ == "__main__":
    main()
