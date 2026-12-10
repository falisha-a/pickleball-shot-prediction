#!/usr/bin/env python3
"""Presentation figures -> outputs/presentation/ (reads outputs/shot_pose_final and outputs/shot_type; read-only).
    hitter_near.png / hitter_far.png   4-frame strip (0.4 s, 0.2 s before contact, contact, 0.2 s after) of one hitter
    macro_f1_vs_k.png (+ _shots4plus)  how-early curves, copied from the model run
    confusion_pose_RF.png              row-normalised confusion matrix (shot 3+, k=0) with counts
    summary_table.png                  model comparison at k=0 plus kept/dropped counts
"""
import glob, json, shutil, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import run_shot_pose as R
import argparse
_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--out-dir", default=str(REPO / "outputs" / "presentation"))
_ap.add_argument("--st-dir", default=str(REPO / "outputs" / "shot_type_v2_no_other"), help="shot_type_model.py output dir")
_ap.add_argument("--run-dir", default=str(REPO / "outputs" / "shot_pose_final"), help="run_shot_pose.py output dir")
_a, _ = _ap.parse_known_args()
OUT, ST, RUN = Path(_a.out_dir), Path(_a.st_dir), Path(_a.run_dir); OUT.mkdir(parents=True, exist_ok=True)
# which evaluation to show: the test games if there are any, else val, else leave-one-rally-out
_res = pd.read_csv(ST / "results.csv")
EV = next(e for e in ("test", "val", "loro") if (_res["eval"] == e).any())
TAG = "" if EV == "loro" else f"_{EV}"
EV_NAME = {"loro": "leave-one-rally-out", "val": "validation games", "test": "test games"}[EV]


def pick(side):
    """best-looking kept hitter on this side: labelled dink/speed-up/drop/drive, strong swing and a clear margin."""
    best = None
    for g in sorted(d.name for d in RUN.iterdir() if (d / "shots_manifest.csv").exists()):
        M = pd.read_csv(RUN / g / "shots_manifest.csv"); M["game"] = g
        M = M[(M.status == "ok") & (M.hitter_side == side) & M.shot_type.isin(["D", "SP", "tsDrp", "tsDrv"]) & (M.hitter_margin >= 2)]
        for r in M.sort_values("hitter_swing", ascending=False).head(15).itertuples():
            best = best or (g, r)
            break
    return best


def clip_for(g, row):
    """cached clip (named by clip span, not by the manifest's per-cut segment id) that covers the shot's window"""
    for f in glob.glob(str(REPO / "data" / "shots" / g / "span*.mp4")):
        p = Path(f).stem.split("_"); st = float(p[1]); c = cv2.VideoCapture(f); d = c.get(7) / c.get(5)
        if st <= row.win_start_used + 0.01 and st + d >= row.win_end_used - 0.01:
            return f, st
    raise SystemExit(f"no cached clip for {row.shot_id}")


def strip(side):
    g, row = pick(side)
    z = np.load(RUN / g / "pose.npz"); det = {k: z[k] for k in ("t", "span_id", "track_id", "box", "box_conf", "kpts")}
    f, st = clip_for(g, row); fps = cv2.VideoCapture(f).get(5)
    sd = {k: v[det["span_id"] == int(row.span_id)] for k, v in det.items()}
    tmp = OUT / f"_{row.shot_id}.mp4"
    R.render_overlay(f, st, False, sd, row, (1920, 1080), tmp, fps)
    cap = cv2.VideoCapture(str(tmp)); frames = []
    for dt in (-0.4, -0.2, 0, 0.2):
        cap.set(1, int(round((row.contact_sec + dt - row.win_start_used) * fps))); frames.append(cap.read()[1])
    m = (sd["track_id"] == int(row.hitter_track_id)) & (abs(sd["t"] - row.contact_sec) < 0.5)
    b = sd["box"][m]; x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    pad = 0.35 * max(x1 - x0, y1 - y0); x0, y0 = int(max(x0 - pad, 0)), int(max(y0 - pad, 0)); x1, y1 = int(x1 + pad), int(y1 + pad)
    crops = [cv2.resize(fr[y0:y1, x0:x1], (int(380 * (x1 - x0) / (y1 - y0)), 380)) for fr in frames]
    fig, ax = plt.subplots(1, 4, figsize=(11, 3.6))
    for a_, im, lab in zip(ax, crops, ["0.4 s before", "0.2 s before", "contact", "0.2 s after"]):
        a_.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); a_.set_title(lab, fontsize=10); a_.axis("off")
    cls = {"D": "dink", "SP": "speed-up", "HB": "other (incl. hand battle)", "tsDrp": "drop", "tsDrv": "drive"}[row.shot_type]
    fig.suptitle(f"{side.capitalize()}-side hitter ({g} rally {row.rally_nbr} shot {row.shot_nbr}, {cls}); box height ~{int(y1 - y0 - 2 * pad)} px", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / f"hitter_{side}.png", dpi=170); plt.close(fig); tmp.unlink()
    cv2.imwrite(str(OUT / f"hitter_{side}_fullframe.png"), frames[2])
    print(side, g, row.shot_id, cls)


def confusion():
    cm = pd.read_csv(ST / f"confusion_pose_RF_k0{TAG}.csv", index_col=0); cls = [c[5:] for c in cm.index]
    v = cm.to_numpy(); pct = v / v.sum(1, keepdims=True).clip(1)
    fig, ax = plt.subplots(figsize=(6.4, 5.0)); ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cls)), cls, rotation=30, ha="right"); ax.set_yticks(range(len(cls)), cls)
    for i in range(len(cls)):
        for j in range(len(cls)):
            ax.text(j, i, f"{v[i, j]}\n{pct[i, j]:.0%}", ha="center", va="center", fontsize=9, color="white" if pct[i, j] > .5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"Pose RF, rally shots 3+, k=0 ({EV_NAME})\ncounts and % of each true class", fontsize=9, loc="right")
    fig.tight_layout(); fig.savefig(OUT / "confusion_pose_RF.png", dpi=170); plt.close(fig)


SUBSETS = [("shot 3 only", "Shot 3 (drop vs drive)"), ("shots 4+", "Shots 4+ (dink vs speed-up)")]
NAMES = ["majority", "context LR", "pose LR", "pose RF", "pose+ctx RF"]


def class_n(ev_subset):
    """smallest class size in a subset, from the saved out-of-fold predictions (for the <30 flag)"""
    pr = pd.read_csv(ST / "predictions_rally3plus.csv")
    m = {"shot 3 only": pr.shot_nbr == 3, "shots 4+": pr.shot_nbr >= 4, "all": pr.shot_nbr >= 3}[ev_subset]
    return int(pr[m].cls.value_counts().min())


def table():
    r = _res[(_res.k == 0) & (_res.task == "rally 3+") & (_res["eval"] == EV)]
    rows, flags = [], []
    for sub, label in SUBSETS:
        rows.append([label, "", "", "", ""]); flags.append("head")
        for m in NAMES:
            x = r[(r.model == m) & (r.subset == sub)]
            if x.empty:
                continue
            x = x.iloc[0]
            rows.append([f"   {m}", f"{x.accuracy:.2f}", f"{x.macro_f1:.2f} \u00b1 {x.f1_std:.2f}", f"{x.n}", f"{x.n_rallies}"]); flags.append("row")
        flags_small = class_n(sub) < 30
        if flags_small:
            rows[[i for i, f in enumerate(flags) if f == "head"][-1]][0] += "  *"
    fig, ax = plt.subplots(figsize=(7.6, 4.6)); ax.axis("off")
    t = ax.table(cellText=rows, colLabels=["", "accuracy", "macro F1 \u00b1 std", "shots", "rallies"], loc="center", cellLoc="center",
                 colWidths=[0.38, 0.14, 0.22, 0.12, 0.14])
    t.auto_set_font_size(False); t.set_fontsize(9.5); t.scale(1, 1.45)
    for (i, j), c in t.get_celld().items():
        if i == 0: c.set_facecolor("#dbe7f3"); c.set_text_props(weight="bold")
        elif flags[i - 1] == "head": c.set_facecolor("#f0f0f0"); c.set_text_props(weight="bold")
        if j == 0 and i > 0: c.set_text_props(ha="left"); c._loc = "left"
    ax.set_title(f"Shot type from pre-contact pose ({EV_NAME}, k=0, G4+G6, 'other' excluded)", fontsize=10)
    fig.text(0.02, 0.02, "std = bootstrap over rallies.  * a class in this subset has fewer than 30 shots.\n"
             "majority scores ~0 on shot 3: leave-one-rally-out artifact with two near-balanced classes (chance is ~0.54).", fontsize=7)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(OUT / "summary_table.png", dpi=170); plt.close(fig)


def howearly(subset, fname, title):
    r = _res[(_res.task == "rally 3+") & (_res.subset == subset) & (_res["eval"] == EV)]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for m in NAMES:
        g = r[r.model == m].sort_values("k")
        base = m in ("majority", "context LR")
        ax.errorbar(g.k + (0 if base else {"pose LR": -0.4, "pose RF": 0, "pose+ctx RF": 0.4}[m]), g.macro_f1, yerr=None if base else g.f1_std,
                    marker="o", capsize=3, ls="--" if base else "-", label=m)
    n, nr = int(r.n.iloc[0]), int(r.n_rallies.iloc[0])
    ax.set_xlabel("frames before contact where the sequence ends (k)   (15 frames = 0.5 s)")
    ax.set_ylabel("macro F1"); ax.set_ylim(0, 1); ax.set_xticks([0, 5, 10, 15]); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_title(f"{title}\n{n} shots, {nr} rallies; bars = bootstrap std over rallies" + ("  [n<30]" if n < 30 else ""), fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / fname, dpi=170); plt.close(fig)


if __name__ == "__main__":
    strip("near"); strip("far"); confusion(); table()
    howearly("all", "macro_f1_vs_k.png", "How early: all rally shots 3+ (drive/drop/dink/speed-up)")
    howearly("shot 3 only", "macro_f1_vs_k_shot3.png", "How early: shot 3 (drop vs drive)")
    howearly("shots 4+", "macro_f1_vs_k_shots4plus.png", "How early: shots 4+ (dink vs speed-up)")
    print("saved to", OUT)
