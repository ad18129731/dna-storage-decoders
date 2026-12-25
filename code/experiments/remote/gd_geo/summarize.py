import pandas as pd
import numpy as np
df = pd.read_csv('blocks.csv')
assert len(df)==32 and df.notna().all().all()
assert df.groupby('seed')['mode'].apply(lambda modes: sorted(modes)==['agp','full','gd','hybrid']).all()
assert np.allclose(df.total_s,df.prep_s+df.app_s+df.ldpc_s)
assert (df.first_errors >= df.excluded-df.recovered_excluded).all()
df['retry'] = df['rounds']>1
df['failed'] = df.final_errors>0
df['baseline'] = df.seed.map(df[df['mode']=='full'].set_index('seed').total_s)
df['half'] = df.total_s <= .5*df.baseline
groups = df.groupby(['alpha','mode'])
s = groups[['mean_k','p10','p90','prep_s','app_s','ldpc_s','first_s','total_s','iterations','baseline']].mean()
s['speedup'] = s.baseline/s.total_s
s['time_pct'] = 100/s.speedup
s['miss_pct'] = 100*groups.excluded.mean()/2048
s = s.join(groups[['excluded','recovered_excluded','retry','failed','half','final_errors']].sum())
s.to_csv('summary.csv')
print(s.round(3).to_string())
pruned = df[df['mode'].isin(['agp','hybrid'])]
assert (pruned.groupby('seed')[['mean_k','excluded']].nunique()==1).all().all()
paired = df.pivot(index=['alpha','seed'], columns='mode',values='total_s')
print(paired.round(3))
print('pooled speedups',paired.full.sum()/paired.sum())
