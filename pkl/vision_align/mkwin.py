import sys; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); import rallydp as D, numpy as np, pandas as pd
shots, gid, onsets, first, end, out = sys.argv[1:7]
s=pd.read_csv(shots); g=s[(s.game_id==gid)&s.log_rel_sec.notna()].sort_values(['rally_nbr','shot_nbr'])
R=[(len(x),x.log_rel_sec.min(),x.log_rel_sec.max()) for _,x in g.groupby('rally_nbr')]
first=float(first); O=np.sort(np.r_[np.load(onsets), first+0.3])
a=D.assign(R,O,first=first+0.3,end=float(end),per_shot=0.9,brk=9)
np.save(out, np.array([np.nan if x is None else x for x in a])); print(gid, len(R),'rallies,', sum(x is not None for x in a),'matched to a seen serve')
