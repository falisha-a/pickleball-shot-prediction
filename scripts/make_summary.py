#!/usr/bin/env python3
"""One-stop summary for the slides: outputs/presentation/summary.csv + summary.md (+ regenerates the figures).

Reads (read-only): outputs/shot_pose_final/<game>/{summary.json, shots_manifest.csv}, outputs/near_far_stats.csv,
outputs/shot_type_v2_no_other (headline) and outputs/shot_type_v2_full (full, backup) from shot_type_model.py.
Run the models first:
    python scripts/shot_type_model.py --no-other --no-figs --out-dir outputs/shot_type_v2_no_other
    python scripts/shot_type_model.py --no-figs --out-dir outputs/shot_type_v2_full
Any number based on fewer than 30 shots is marked [n<30] / small_n=True.
"""
import json, subprocess, sys
from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import shot_type_model as S

RUN = REPO / "outputs" / "shot_pose_final"
OUT = REPO / "outputs" / "presentation"; OUT.mkdir(parents=True, exist_ok=True)
HEAD, FULL = REPO / "outputs" / "shot_type_v2_no_other", REPO / "outputs" / "shot_type_v2_full"
rows = []   # section, group, item, value, n, note


def add(section, group, item, value, n="", note=""):
    flag = (" [n<30]" if isinstance(n, (int, float)) and n != "" and n < 30 else "")
    rows.append(dict(section=section, group=group, item=item, value=value, n=n, note=(note + flag).strip()))


BUCKETS = [("no usable contact time", ["no contact time", "annotator skipped", "unverified", "interpolated"]),
           ("not the wide camera view", ["not wide view", "camera cut"]),
           ("hitter unclear", ["hitter not found", "hitter ambiguous", "hitter uncertain"]),
           ("rally side ambiguous (parity)", ["rally side ambiguous"]),
           ("video unavailable / other", ["video unavailable"])]


def bucket(reason):
    r = str(reason)
    for name, keys in BUCKETS:
        if any(k in r for k in keys):
            return name
    return "video unavailable / other"


# ---------------------------------------------------------------- 1. pipeline
games = sorted(d.name for d in RUN.iterdir() if (d / "shots_manifest.csv").exists())
tot = dict(total=0, timed=0, sent=0, kept=0); drops = {}
for g in games:
    M = pd.read_csv(RUN / g / "shots_manifest.csv")
    no_time = M.reason.fillna("").str.contains("no contact time|annotator skipped")
    t = dict(total=len(M), timed=int((~no_time).sum()), sent=int(M.selected.sum()), kept=int((M.status == "ok").sum()))
    for k, v in t.items():
        tot[k] += v; add("1 pipeline", g, k.replace("sent", "sent to pose"), v)
    for r in M[M.status != "ok"].reason:
        drops[bucket(r)] = drops.get(bucket(r), 0) + 1
for k, v in tot.items():
    add("1 pipeline", "all", k.replace("sent", "sent to pose"), v)
for name, _ in BUCKETS:
    add("1 pipeline", "all", f"dropped: {name}", drops.get(name, 0), note=f"{100 * drops.get(name, 0) / tot['total']:.0f}% of all shots")
assert sum(drops.values()) + tot["kept"] == tot["total"]

kept = S.load_shots([str(RUN)], str(REPO / "pkl"))
cc = kept.cls.fillna("no class (unlabeled / unknown)").value_counts()
for c, n in cc.items():
    add("1 pipeline", "kept shots by class", c, int(n), int(n))

# ---------------------------------------------------------------- 2. pose quality
nf = pd.read_csv(REPO / "outputs" / "near_far_stats.csv")
for side, g in nf.groupby("side"):
    n = len(g)
    add("2 pose quality", side, "kept shots", n, n)
    add("2 pose quality", side, "hitter found (% of window frames, mean)", round(g.frames_found.mean(), 1), n)
    add("2 pose quality", side, "median player height (px)", round(g.box_h_px.median()), n)
    add("2 pose quality", side, "median wrist jitter (px)", round(g.jitter_px.median(), 1), n)
    add("2 pose quality", side, "median wrist jitter (torso lengths)", round(g.jitter_torso.median(), 3), n)
    add("2 pose quality", side, "mean wrist keypoint confidence", round(g.wrist_conf.mean(), 2), n)
add("2 pose quality", "far crop", "both far players found, with crop (% frames)", 98, 120, "measured earlier on 120 G4/G6 frames, not re-measured")
add("2 pose quality", "far crop", "both far players found, no crop (% frames)", 72, 120, "same frames")

# ---------------------------------------------------------------- 3 + 4. shot type
LABEL = {"shot 3 only": "shot 3 (drop vs drive)", "shots 4+": "shots 4+ (dink vs speed-up)", "all": "all shots 3+"}
for tag, d in (("headline (other excluded)", HEAD), ("backup (with 'other (incl. hand battle)')", FULL)):
    res = pd.read_csv(d / "results.csv"); res = res[res.task == "rally 3+"]
    pr = pd.read_csv(d / "predictions_rally3plus.csv")
    for sub in ("shot 3 only", "shots 4+", "all"):
        m = {"shot 3 only": pr.shot_nbr == 3, "shots 4+": pr.shot_nbr >= 4, "all": pr.shot_nbr >= 3}[sub]
        vc = pr[m].cls.value_counts(); maj = round(float(vc.max() / vc.sum()), 3)
        small_cls = ", ".join(f"{c}={n}" for c, n in vc.items() if n < 30)
        for model in ("majority", "context LR", "pose RF", "pose LR", "pose+ctx RF"):
            x = res[(res.subset == sub) & (res.model == model) & (res.k == 0)].iloc[0]
            note = f"{int(x.n_rallies)} rallies; acc std {x.acc_std}; F1 std {x.f1_std}; majority share of data {maj}"
            if model == "majority" and sub == "shot 3 only":
                note += "; ~0 is a leave-one-rally-out artifact (two near-balanced classes), chance is ~%.2f" % maj
            if small_cls:
                note += f"; classes <30 shots: {small_cls}"
            add("3 shot type " + tag, LABEL[sub], f"{model}: accuracy", x.accuracy, int(x.n), note)
            add("3 shot type " + tag, LABEL[sub], f"{model}: macro F1", x.macro_f1, int(x.n), note)
        if d == HEAD:
            for model in ("pose LR", "pose RF", "pose+ctx RF", "context LR", "majority"):
                for k in (0, 5, 10, 15):
                    x = res[(res.subset == sub) & (res.model == model) & (res.k == k)].iloc[0]
                    add("4 how early (headline)", LABEL[sub], f"{model}: macro F1 at k={k}", x.macro_f1, int(x.n),
                        f"std {x.f1_std} (bootstrap over {int(x.n_rallies)} rallies)")

df = pd.DataFrame(rows); df.to_csv(OUT / "summary.csv", index=False)
print(f"wrote {OUT / 'summary.csv'} ({len(df)} rows)")
subprocess.run([sys.executable, str(REPO / "scripts" / "make_presentation_figs.py"), "--st-dir", str(HEAD)], check=True)
