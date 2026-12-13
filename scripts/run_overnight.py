#!/usr/bin/env python3
"""Overnight pose run on pre-downloaded videos: test game, then val game, then the train games round robin by rally.

    python scripts/prefetch_videos.py --game G35 G22 G28 G30 G36 G37
    caffeinate -is python scripts/run_overnight.py --hours 7

Everything is checkpointed per span under outputs/shot_pose_zone/<game>/spans/, so running the same command again (a
second night, or after a crash) continues where it stopped. Train games take one whole rally each in turn, in an order
spread through the game, so every train game has data even when the time runs out. A failing rally or game is logged to
outputs/overnight.log and the run goes on."""
import argparse, json, sys, time, traceback
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_shot_pose as R


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--first", nargs="*", default=["G35", "G22"], help="games to finish completely, in this order")
    ap.add_argument("--round-robin", nargs="*", default=["G28", "G30", "G36", "G37"])
    ap.add_argument("--hours", type=float, default=7.0, help="start no new work after this long")
    ap.add_argument("--save-every", type=int, default=5, help="rewrite train-game outputs every N rounds")
    ap.add_argument("--out-dir", default=str(R.REPO / "outputs" / "shot_pose_zone"))
    ap.add_argument("--log", default=str(R.REPO / "outputs" / "overnight.log"))
    o = ap.parse_args()
    t0 = time.time()
    left = lambda: o.hours * 3600 - (time.time() - t0)
    out = Path(o.out_dir); out.mkdir(parents=True, exist_ok=True)
    games_df = pd.read_csv(R.REPO / "pkl" / "games.csv")

    def log(line):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}"
        print(line, flush=True)
        with open(o.log, "a") as f:
            f.write(line + "\n")

    def csv_args(game):
        """A hand-tapped game uses ONLY its taps: --csv-tol -1 means no automatic time is ever confirmed by a nearby tap."""
        return ["--csv-tol", "-1"] if (R.REPO / "pkl" / "labels" / f"{game}_taps.csv").exists() else []

    def run(game, *extra):
        """One process_game call; returns its summary, or None if it raised."""
        a = R.build_parser().parse_args(["--game", game, "--sample", "0", "--video-dir", str(R.DATA / "games"),
                                         "--out-dir", str(out), *csv_args(game), *extra])
        try:
            return R.process_game(game, a, games_df)
        except KeyboardInterrupt:
            raise
        except BaseException as e:
            traceback.print_exc()
            log(f"{game} FAILED ({' '.join(extra) or 'whole game'}): {type(e).__name__}: {e}")

    def report(game, res, label):
        if res and "skipped" in res:
            log(f"{game} SKIPPED: {res['skipped']}")
        elif res:
            log(f"{game} {label}: kept {res.get('processed_ok', 0)}/{res.get('selected', 0)} "
                f"spans_failed={res.get('spans_failed', 0)} dropped={res.get('dropped_after_pose', {})}")

    log(f"start: first={o.first} round_robin={o.round_robin} hours={o.hours}")
    for g in o.first:
        done = out / g / "DONE"
        if done.exists():
            log(f"{g} already finished"); continue
        if left() <= 0:
            log(f"{g} not started: out of time"); continue
        res = run(g)
        report(g, res, "FINISHED")
        if res and "skipped" not in res and not res.get("spans_failed"):
            done.write_text("done")

    # --- round robin over the train games ---
    todo, finished = {}, {}
    for g in o.round_robin:
        try:
            M = R.build_manifest(g, R.REPO / "pkl", 1.0, 0.5, -1.0 if csv_args(g) else 1.0)
        except BaseException as e:
            log(f"{g} FAILED (manifest): {e}"); continue
        rallies = sorted(int(r) for r in M[M.status == "eligible"].rally_nbr.unique())
        order = sorted(rallies, key=lambda r: (rallies.index(r) * 0.618034) % 1)   # spread through the game
        f = out / g / "rallies_done.json"
        finished[g] = json.loads(f.read_text()) if f.exists() else []
        todo[g] = [r for r in order if r not in finished[g]]

    def save(g, label):
        if finished.get(g):
            report(g, run(g, "--rallies", *map(str, sorted(finished[g]))), f"{label} ({len(finished[g])} rallies done, "
                   f"{len(todo[g])} left)")

    rounds, dirty = 0, set()
    while any(todo.values()) and left() > 0:
        for g in o.round_robin:
            if not todo.get(g) or left() <= 0:
                continue
            r = todo[g].pop(0)
            res = run(g, "--rallies", str(r), "--pose-only")
            if res and "skipped" in res:
                log(f"{g} SKIPPED: {res['skipped']}"); todo[g] = []
            elif res and not res.get("spans_failed"):
                finished[g].append(r); dirty.add(g)
                (out / g).mkdir(parents=True, exist_ok=True)
                (out / g / "rallies_done.json").write_text(json.dumps(finished[g]))
            else:
                log(f"{g} rally {r} not completed (will be retried on the next run)")
        rounds += 1
        if rounds % o.save_every == 0:
            for g in sorted(dirty):
                save(g, "saved")
            dirty.clear()
    for g in o.round_robin:
        save(g, "FINAL")
    log(f"stopped after {(time.time() - t0) / 3600:.1f} h; " +
        ", ".join(f"{g}: {len(finished[g])} done/{len(todo[g])} left" for g in todo))


if __name__ == "__main__":
    main()
