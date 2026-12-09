import sys, pandas as pd, numpy as np
s=pd.read_csv(sys.argv[1]); gid=sys.argv[2]; tp=pd.read_csv(f'labels/{gid}_taps.csv')
m=tp[['shot_id','rally_nbr','shot_nbr','contact_sec']].merge(s[['shot_id','contact_sec','align_method']],on='shot_id',suffixes=('_tap',''))
m['err']=m.contact_sec-m.contact_sec_tap; e=m.err.abs()
print(f'{gid}: n={len(m)} timed={m.contact_sec.notna().sum()} median|err|={e.median():.2f} <0.2s={(e<0.2).mean():.0%} <0.5s={(e<0.5).mean():.0%}')
r=m.groupby('rally_nbr').err.median().round(2)
print('per-rally median err:', r.to_dict())
