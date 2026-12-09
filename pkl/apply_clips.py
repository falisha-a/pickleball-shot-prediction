"""Point games.csv at the per-game clips: python apply_clips.py  (run in pkl/)"""
import pandas as pd
g = pd.read_csv("games.csv", dtype={"local_file": object, "notes": object})
c = pd.read_csv("clips/clips_index.csv")
for r in c.itertuples():
    for gid in r.game_id.split("_"):
        m = g.game_id == gid
        g.loc[m, "local_file"] = f"clips/{r.local_file}"
        g.loc[m, "file_start_sec"] = r.file_start_sec
        g.loc[m, "fps"] = None          # re-measured from the new file by the tools
g.to_csv("games.csv", index=False)
print("updated", len(c), "clips")
