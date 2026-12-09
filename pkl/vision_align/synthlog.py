# give games without log times a stand-in log_rel_sec (shots 1.1 s apart, 20 s between rallies)
import sys, pandas as pd, numpy as np
p, gid = sys.argv[1], sys.argv[2]
s = pd.read_csv(p); m = s.game_id == gid
g = s[m].sort_values(['rally_nbr', 'shot_nbr']); t = 0.0; out = {}
for _, x in g.groupby('rally_nbr'):
    for i, ix in enumerate(x.index): out[ix] = t + 1.1 * i
    t += 1.1 * len(x) + 20
s.loc[list(out), 'log_rel_sec'] = pd.Series(out)
s.to_csv(p, index=False); print(gid, len(out), 'stand-in log times')
