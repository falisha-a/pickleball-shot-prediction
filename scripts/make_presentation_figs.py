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
_ap.add_argument("--st-dir", default=str(REPO / "outputs" / "shot_type"), help="shot_type_model.py output dir")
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
    for g in ("G4", "G6"):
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


def table():
    r = _res[(_res.k == 0) & (_res.task == "rally 3+") & (_res["eval"] == EV)]
    names = ["majority", "context LR", "pose LR", "pose RF", "pose+ctx RF"]
    rows = []
    for m in names:
        row = [m]
        for sub in ("all", "shots 4+"):
            x = r[(r.model == m) & (r.subset == sub)].iloc[0]; row += [f"{x.accuracy:.2f}", f"{x.macro_f1:.2f}"]
        rows.append(row)
    n_all, n4 = int(r[r.subset == "all"].n.iloc[0]), int(r[r.subset == "shots 4+"].n.iloc[0])
    fig, ax = plt.subplots(figsize=(7.2, 2.9)); ax.axis("off")
    t = ax.table(cellText=rows, colLabels=["model", f"3+ acc\n(n={n_all})", "3+ macro F1", f"shots 4+ acc\n(n={n4})", "4+ macro F1"],
                 loc="center", cellLoc="center"); t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 1.7)
    for (i, j), c in t.get_celld().items():
        if i == 0: c.set_facecolor("#dbe7f3"); c.set_text_props(weight="bold")
    ax.set_title(f"Shot type from pre-contact pose, {EV_NAME} (k=0)", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "summary_table.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    strip("near"); strip("far"); confusion(); table()
    for f in ("macro_f1_vs_k", "macro_f1_vs_k_shots4plus"):
        shutil.copy(ST / f"{f}{TAG}.png", OUT / f"{f}.png")
    print("saved to", OUT)
