#!/usr/bin/env python3
"""Zone model without pose: predict where the opponent will hit the next ball from, using charted data only.

    python scripts/zone_model.py                    # train, pick nothing by hand, score val and test
    python scripts/zone_model.py --net-cutoff 11    # "kitchen" = opponent hits from within 11 ft of the net

DATA (read only)   pkl/shot.csv, rally.csv, game.csv, player.csv: ~292,000 shots with a next hit, 768 matches.
                   No video, timestamps or pose needed. Game and shot ids match pkl/shots.csv.
TARGET             6 zones = left / middle / right third x kitchen / deep, from next_loc_x/y. next_loc is where the NEXT
                   player hits the ball (not the bounce). Spots outside the lines count in the nearest zone.
INPUTS             only things known when the ball is hit: where the hitter is, the last 4 shots (position and type),
                   where the hitter, partner and both opponents last hit from, handedness, gender, rating, skill level.
                   The type of the shot being hit is NOT used: its definition depends on where the opponents stand
                   (for example "Repel" vs "Dink"), so it gives part of the answer away. --with-shot-type shows how much.
SPLIT              by match, so no match is in two splits. Test = the matches of OUR_GAMES (aligned for pose) plus a random
                   15% of the others; validation = another 15%; the rest is train. Players can appear in several matches.
OUTPUT             outputs/zone_model/: results.csv, per_game.csv, confusion_test.csv, model.joblib,
                   our_games_predictions.csv (probabilities per shot_id, for comparing with a pose model later)
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

REPO = Path(__file__).resolve().parents[1]
ZONES = ["left-kitchen", "left-deep", "middle-kitchen", "middle-deep", "right-kitchen", "right-deep"]
OUR_GAMES = ["G22", "G28", "G30", "G35", "G36", "G37"]
COURT_W = 20.0
SKILL = {"2.5": 2.5, "3.0": 3, "3.5": 3.5, "4.0": 4, "4.5": 4.5, "5.0": 5, "5.5": 5.5, "Senior Pro": 6, "Pro": 6.5}
SIDES = ["srv_team_rs_player_id", "srv_team_ls_player_id", "rtrn_team_rs_player_id", "rtrn_team_ls_player_id"]


def load(pkl):
    shot = pd.read_csv(pkl / "shot.csv")
    rally = pd.read_csv(pkl / "rally.csv")
    game = pd.read_csv(pkl / "game.csv", dtype={"skill_lvl": str})
    player = pd.read_csv(pkl / "player.csv").drop_duplicates("player_id").set_index("player_id")
    d = shot.merge(rally[["rally_id", "game_id", "match_id", "rally_nbr"] + SIDES], on="rally_id")
    d = d.merge(game[["game_id", "skill_lvl"]], on="game_id")
    return d.sort_values(["rally_id", "shot_nbr"]).reset_index(drop=True), player


def add_zone(d, cutoff):
    side = np.where(d.next_loc_x < COURT_W / 3, 0, np.where(d.next_loc_x < 2 * COURT_W / 3, 1, 2))
    return side * 2 + (d.next_loc_y >= cutoff).astype(int).to_numpy()


def features(d, player, with_type=False):
    """One row per shot, from the current hit position and EARLIER shots of the same rally."""
    code = d.shot_type.astype("category").cat.codes
    w = d.assign(st=code)
    k = w.groupby("rally_id")
    f = {"shot_nbr": d.shot_nbr, "loc_x": d.loc_x, "loc_y": d.loc_y}
    for i in range(1, 5):
        for c in ("loc_x", "loc_y", "st"):
            f[f"p{i}_{c}"] = k[c].shift(i)
    pos = lambda i, c: d[c] if i == 0 else f[f"p{i}_{c}"]
    for a, b in ((0, 1), (0, 2), (1, 3)):
        f[f"dx{a}{b}"] = pos(a, "loc_x") - pos(b, "loc_x")
        f[f"dy{a}{b}"] = pos(a, "loc_y") - pos(b, "loc_y")

    serving = (d.shot_nbr % 2 == 1).to_numpy()
    srs, sls, rrs, rls = (d[c].to_numpy() for c in SIDES)
    rs, ls = np.where(serving, srs, rrs), np.where(serving, sls, rls)
    hit = d.player_id.to_numpy()
    who = {"self": hit, "partner": np.where(hit == rs, ls, np.where(hit == ls, rs, None)),
           "opp_rs": np.where(serving, rrs, srs), "opp_ls": np.where(serving, rls, sls)}
    f["hitter_right_side"] = (hit == rs).astype(int) - (hit == ls).astype(int)

    # where each of the four players last hit from, and how many shots ago
    state = {f"{n}_{q}": np.full(len(d), np.nan) for n in who for q in ("x", "y", "ago")}
    rid, x, y, nbr = d.rally_id.to_numpy(), d.loc_x.to_numpy(), d.loc_y.to_numpy(), d.shot_nbr.to_numpy()
    last, cur = {}, None
    for i in range(len(d)):
        if rid[i] != cur:
            cur, last = rid[i], {}
        for n, ids in who.items():
            p = last.get(ids[i])
            if p:
                state[n + "_x"][i], state[n + "_y"][i], state[n + "_ago"][i] = p[0], p[1], nbr[i] - p[2]
        last[hit[i]] = (x[i], y[i], nbr[i])              # stored AFTER use: never sees the current or later shots
    f.update(state)

    for n, ids in who.items():
        ids = pd.Series(ids)
        f[n + "_left_handed"] = (ids.map(player.dom_hand) == "L").astype(int)
        f[n + "_male"] = ids.map(player.gender).map({"M": 1, "F": 0})
        f[n + "_dupr"] = pd.to_numeric(ids.map(player.doubles_dupr), errors="coerce")
    f["skill"] = d.skill_lvl.map(SKILL)
    if with_type:
        f["this_shot_type"] = code
    return pd.DataFrame(f)


def split(d, seed=0):
    ours = set(d[d.game_id.isin(OUR_GAMES)].match_id)
    m = np.array(sorted(set(d.match_id) - ours))
    np.random.default_rng(seed).shuffle(m)
    n = int(0.15 * len(m))
    return np.where(d.match_id.isin(set(m[:n]) | ours), "test", np.where(d.match_id.isin(m[n:2 * n]), "val", "train"))


def make_model():
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=100,
                                          l2_regularization=1.0, max_features=0.5, early_stopping=True,
                                          validation_fraction=0.05, n_iter_no_change=20, random_state=0)


def score(z, prob):
    pred = prob.argmax(1)
    top2 = (np.argsort(-prob, axis=1)[:, :2] == z[:, None]).any(1).mean()
    return dict(n=len(z), accuracy=round(accuracy_score(z, pred), 3), top2_accuracy=round(float(top2), 3),
                macro_f1=round(f1_score(z, pred, average="macro", labels=range(6), zero_division=0), 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pkl", default=str(REPO / "pkl"))
    ap.add_argument("--out-dir", default=str(REPO / "outputs" / "zone_model"))
    ap.add_argument("--net-cutoff", type=float, default=7.0, help="kitchen/deep boundary in ft from the net (default 7)")
    ap.add_argument("--with-shot-type", action="store_true", help="also use this shot's type (leaks opponent position)")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    d, player = load(Path(a.pkl))
    X = features(d, player, a.with_shot_type)
    keep = (d.next_loc_x.notna() & d.next_loc_y.notna()).to_numpy()      # the last shot of a rally has no next hit
    d, X = d[keep].reset_index(drop=True), X[keep].reset_index(drop=True)
    z, sp = add_zone(d, a.net_cutoff), split(d)
    tr = sp == "train"
    print(f"{len(d)} shots, {d.match_id.nunique()} matches; " + ", ".join(f"{s} {(sp == s).sum()}" for s in ("train", "val", "test")))

    model = make_model().fit(X[tr], z[tr])
    prob = model.predict_proba(X)
    n = d.shot_nbr.to_numpy()
    # baseline: the most common zone for that shot number (1, 2, 3, 4+) in the training matches
    phase = np.minimum(n, 4)
    base = np.zeros_like(prob)
    for q in (1, 2, 3, 4):
        base[phase == q] = np.bincount(z[tr & (phase == q)], minlength=6) / (tr & (phase == q)).sum()

    ours = d.game_id.isin(OUR_GAMES).to_numpy()
    rows = []
    for ename, em in (("val", sp == "val"), ("test", sp == "test"), ("test: our 6 games", ours)):
        for sname, sm in (("all shots", n >= 1), ("shots 3+", n >= 3)):
            for mname, p in (("baseline (shot number)", base), ("zone model", prob)):
                rows.append(dict(eval=ename, subset=sname, model=mname, **score(z[em & sm], p[em & sm])))
    res = pd.DataFrame(rows)
    res.to_csv(out / "results.csv", index=False)
    per = pd.DataFrame([dict(game=g, **score(z[m], prob[m])) for g in OUR_GAMES for m in [(d.game_id == g).to_numpy()]])
    per.to_csv(out / "per_game.csv", index=False)
    te = sp == "test"
    cm = confusion_matrix(z[te], prob[te].argmax(1), labels=range(6))
    pd.DataFrame(cm, index=[f"true {c}" for c in ZONES], columns=[f"pred {c}" for c in ZONES]).to_csv(out / "confusion_test.csv")
    pred = d.loc[ours, ["shot_id", "game_id", "rally_nbr", "shot_nbr"]].copy()
    pred["true_zone"] = [ZONES[i] for i in z[ours]]
    pred["pred_zone"] = [ZONES[i] for i in prob[ours].argmax(1)]
    for i, c in enumerate(ZONES):
        pred["p_" + c] = prob[ours, i].round(4)
    pred.to_csv(out / "our_games_predictions.csv", index=False)
    joblib.dump(dict(model=model, features=list(X.columns), zones=ZONES, net_cutoff=a.net_cutoff), out / "model.joblib")

    print(f"\nRESULTS (kitchen/deep boundary {a.net_cutoff:g} ft)\n" + res.to_string(index=False))
    print("\nper game (none of these matches were trained on)\n" + per.to_string(index=False))
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
