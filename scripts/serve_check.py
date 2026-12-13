#!/usr/bin/env python3
"""Serve check: 8 evenly spaced rallies of a game, frames at serve contact -0.3 / 0 / +0.3 s, to judge by eye whether the
contact time lands on a real serve. Reads the verified times in pkl/verified/<game>_shots.csv when they exist (else
pkl/shots.csv) and only samples rallies whose serve time is not 'unverified time' / 'no time'.
    python scripts/serve_check.py G35 G22        # writes outputs/serve_check_v3/serve_<game>.png and .csv"""
import json, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs" / "serve_check_v3"


def pick(game, n=8):
    v = REPO / "pkl" / "verified" / f"{game}_shots.csv"
    S = pd.read_csv(v if v.exists() else REPO / "pkl" / "shots.csv", low_memory=False)
    S = S[(S.game_id == game) & (S.shot_nbr == 1) & S.contact_sec.notna()].sort_values("rally_nbr")
    if "reason" in S:
        S = S[~S.reason.fillna("").isin(["unverified time", "no time"])]
    return S.iloc[np.unique(np.linspace(0, len(S) - 1, min(n, len(S))).round().astype(int))]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for g in sys.argv[1:]:
        S = pick(g)
        cap = cv2.VideoCapture(json.loads((REPO / "data" / "games" / f"{g}.json").read_text())["video"]); fps = cap.get(5)
        rows = []
        for r in S.itertuples():
            tiles = []
            for off in (-0.3, 0.0, 0.3):
                cap.set(1, int(round((r.contact_sec + off) * fps))); ok, f = cap.read()
                f = cv2.resize(f if ok else np.zeros((1080, 1920, 3), np.uint8), (640, 360))
                cv2.putText(f, f"{g} R{r.rally_nbr} serve {r.contact_sec:.2f}s {off:+.1f}", (6, 24), 0, 0.6, (0, 255, 255), 2)
                tiles.append(f)
            rows.append(np.hstack(tiles))
        cv2.imwrite(str(OUT / f"serve_{g}.png"), np.vstack(rows))
        S[["game_id", "rally_nbr", "contact_sec", "align_method"]].to_csv(OUT / f"serve_{g}.csv", index=False)
        print(g, S.rally_nbr.tolist())


if __name__ == "__main__":
    main()
