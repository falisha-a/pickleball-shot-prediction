#!/usr/bin/env python3
"""Three slide-sized figures -> outputs/presentation/: data_funnel.png, class_counts.png, feature_ablation_shot3.png.
Reads outputs/presentation/summary.csv (funnel), outputs/shot_pose_final (class counts) and outputs/analysis/feature_ablation.csv."""
import sys
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / "scripts"))
import shot_type_model as S
OUT = REPO / "outputs" / "presentation"
BLUE, GREY, RED, INK = "#2f6fa7", "#c9ced6", "#c0392b", "#222222"
plt.rcParams.update({"font.size": 18, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888"})

# ---- 1. funnel
sm = pd.read_csv(OUT / "summary.csv"); sm = sm[(sm.section == "1 pipeline") & (sm.group == "all")].set_index("item").value
stages = [("Shots in log", sm["total"]), ("With contact time", sm["timed"]), ("Sent to pose", sm["sent to pose"]), ("Kept (hitter found)", sm["kept"])]
lost = [("no usable contact time", sm["dropped: no usable contact time"]), None, None]
fig, ax = plt.subplots(figsize=(13, 6.2)); top = stages[0][1]
for i, (name, v) in enumerate(stages):
    y = len(stages) - 1 - i
    ax.barh(y, v, color=BLUE if i == 3 else GREY, height=0.62)
    ax.text(v + top * 0.01, y, f"{int(v):,}", va="center", fontweight="bold", color=INK)
    ax.text(-top * 0.01, y, name, va="center", ha="right", color=INK)
dr = {k: int(sm[k]) for k in sm.index if k.startswith("dropped")}
notes = [f"– {dr['dropped: no usable contact time']} no usable contact time",
         f"– {dr['dropped: not the wide camera view']} not wide camera view",
         f"– {dr['dropped: rally side ambiguous (parity)']} rally side ambiguous\n– {dr['dropped: hitter unclear']} hitter unclear"]
for i, t in enumerate(notes):
    ax.text(top * 0.62, len(stages) - 1.5 - i, t, va="center", fontsize=15, color=RED)
ax.set_xlim(0, top * 1.12); ax.set_yticks([]); ax.set_xticks([]); ax.spines["bottom"].set_visible(False); ax.spines["left"].set_visible(False)
fig.subplots_adjust(left=0.24, right=0.98, top=0.88, bottom=0.04); fig.suptitle("G4 + G6: from every logged shot to usable pose", x=0.02, ha="left", fontsize=20)
fig.savefig(OUT / "data_funnel.png", dpi=170); plt.close(fig)

# ---- 2. class counts (kept shots, 'other' excluded; shot 3 task and shots 4+ task)
df = S.load_shots([str(REPO / "outputs" / "shot_pose_final")], str(REPO / "pkl"))
d3, d4 = df[df.shot_nbr == 3], df[df.shot_nbr >= 4]
bars = [("drop", (d3.cls == "drop").sum(), "shot 3"), ("drive", (d3.cls == "drive").sum(), "shot 3"),
        ("dink", (d4.cls == "dink").sum(), "shots 4+"), ("speed-up", (d4.cls == "speed-up").sum(), "shots 4+")]
fig, ax = plt.subplots(figsize=(11, 6))
cols = [BLUE, BLUE, "#e08a1e", "#e08a1e"]
b = ax.bar([x[0] for x in bars], [x[1] for x in bars], color=cols, width=0.6)
for r, (_, v, _) in zip(b, bars):
    ax.text(r.get_x() + r.get_width() / 2, v + 2, str(int(v)), ha="center", fontweight="bold")
ax.axhline(30, color=RED, ls="--", lw=1.5); ax.text(3.45, 32, "30 shots", color=RED, ha="right", fontsize=15)
ax.set_ylabel("kept shots"); ax.set_ylim(0, max(x[1] for x in bars) * 1.15)
ax.text(0.5, -0.17, "shot 3: drop vs drive", ha="center", transform=ax.get_xaxis_transform(), color=BLUE, fontsize=16)
ax.text(2.5, -0.17, "shots 4+: dink vs speed-up", ha="center", transform=ax.get_xaxis_transform(), color="#b36b00", fontsize=16)
ax.set_title("Kept shots by class ('other' excluded)", loc="left", fontsize=20); fig.tight_layout()
fig.savefig(OUT / "class_counts.png", dpi=170); plt.close(fig)

# ---- 3. feature ablation, shot 3
R = pd.read_csv(REPO / "outputs" / "analysis" / "feature_ablation.csv"); R = R[R.subset.str.startswith("shot 3")]
stg = ["old features", "+ dominant hand", "+ wrist path (final v2)"]
fig, ax = plt.subplots(figsize=(11.5, 6.2)); w = 0.36
for j, (m, c) in enumerate((("pose LR", GREY), ("pose RF", BLUE))):
    r = R[R.model == m].set_index("stage").loc[stg]
    xs = [i + (j - 0.5) * w for i in range(3)]
    ax.bar(xs, r.macro_f1, w * 0.92, yerr=r.boot_std, capsize=4, color=c, label=m, error_kw=dict(ecolor="#555", lw=1.5))
    for x, v in zip(xs, r.macro_f1):
        ax.text(x, v + 0.075, f"{v:.2f}", ha="center", fontsize=15)
ax.axhline(0.54, color=RED, ls="--", lw=2); ax.text(-0.45, 0.555, "chance 0.54", color=RED, ha="left", fontsize=15)
ax.set_xticks(range(3)); ax.set_xticklabels(["old features", "+ dominant hand", "+ wrist path\n(final)"]); ax.set_ylim(0, 0.95)
ax.set_ylabel("macro F1, shot 3 (drop vs drive)"); ax.legend(frameon=False, loc="upper left", fontsize=16)
ax.set_title("Shot 3: what each feature group adds (57 shots)", loc="left", fontsize=20); fig.tight_layout()
fig.savefig(OUT / "feature_ablation_shot3.png", dpi=170); plt.close(fig)
print("ok")
