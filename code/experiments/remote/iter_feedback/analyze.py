"""Check paired identities, summarize attempts, and compare the two retry policies."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest

rows, details = [], []
for path in sorted(Path('raw').glob('*.json')):
    r = json.loads(path.read_text())
    old = json.loads((Path('restart')/path.name).read_text())
    for key in ['seed','order','cuts','alpha','unit']:
        assert old[key]==r[key]
    assert set(r['runs'])=={'full','gd64','agp'}
    for m,h in r['runs'].items():
        previous = old['runs'][m]
        # Same first attempt on every decoder, same complete trajectory for full.
        for j in range(len(previous) if m=='full' else 1):
            for key in ['iterations','errors','parity']:
                assert h[j][key]==previous[j][key],(path,m,j,key)
        assert all(z['method']==m for z in h)
        assert all(not z['parity'] and z['iterations']==20 for z in h[:-1])
        assert len(h)<=4 and (h[-1]['parity'] or len(h)==4)
        for j,z in enumerate(h,1):
            assert np.isclose(z['seconds'],z['prep']+z['app']+z['ldpc'])
            details.append(dict(alpha=r['alpha'],unit=r['unit'],attempt=j,**z))
        rows.append(dict(alpha=r['alpha'],unit=r['unit'],method=m,
            failed=int(h[-1]['errors']!=0),retry=int(len(h)>1),first_failed=int(h[0]['errors']!=0),
            recovered=int(len(h)>1 and h[-1]['errors']==0),rounds=len(h),
            seconds=sum(z['seconds'] for z in h),ldpc_s=sum(z['ldpc'] for z in h),
            iterations=sum(z['iterations'] for z in h),first_s=h[0]['seconds'],
            restart_failed=int(previous[-1]['errors']!=0),old_seconds=sum(z['seconds'] for z in previous),
            # Counterfactual restart based only on the current full decoder times.
            restart_s=h[0]['seconds']+sum(z['seconds'] for z in r['runs']['full'][:3]) if m!='full' and len(h)>1 else
                        sum(z['seconds'] for z in h)))
df = pd.DataFrame(rows).sort_values(['alpha','unit','method'])
rounds = pd.DataFrame(details)
df.to_csv('blocks.csv',index=False)
rounds.to_csv('rounds.csv',index=False)
out = []
for a,g in list(df.groupby('alpha'))+[('all',df)]:
    base = g[g.method=='full']
    for m,b in g.groupby('method'):
        values = b.seconds.to_numpy()
        ref = base.seconds.to_numpy()
        n = len(b)
        lost = (b.failed.to_numpy()==1)&(base.failed.to_numpy()==0)
        gained = (b.failed.to_numpy()==0)&(base.failed.to_numpy()==1)
        ci = binomtest(int(b.failed.sum()),n).proportion_ci() if a!='all' else None
        out.append(dict(alpha=a,method=m,n=n,errors=b.failed.sum(),bler=b.failed.mean(),
            seconds=values.mean(),speedup=ref.sum()/values.sum(),saved_pct=100*(1-values.sum()/ref.sum()),
            retries=b.retry.sum(),rescued=b.recovered.sum(),lost=lost.sum(),gained=gained.sum(),
            prior_errors=b.restart_failed.sum(),restart_s=b.restart_s.mean(),
            goodput=(n-b.failed.sum())*10240/values.sum(),ldpc_s=b.ldpc_s.mean(),
            avg_iterations=b.iterations.mean(),half=(values<=ref/2).sum(),
            lo=ci.low if ci else None,hi=ci.high if ci else None))
s = pd.DataFrame(out)
s.to_csv('summary.csv',index=False)
print(s.iloc[:,:16].round(3).to_string(index=False))
print('Parity passed on a wrong block',len(rounds[rounds.parity & (rounds.errors>0)]))
print('Counts of attempts by round')
print(rounds.groupby(['method','attempt']).agg({'unit':'size','errors':'mean','k':'mean'}).round(2))
