from pathlib import Path
from scipy.stats import binomtest
import numpy as np
import pandas as pd
import json

def summarize():
    rows = []
    for path in sorted(Path('raw').glob('*.json')):
        trial = json.loads(path.read_text())
        runs = trial['runs']
        assert set(runs)=={'agp','gd64','full'}
        for mode,h in runs.items():
            assert 1<=len(h)<=4 and h[0]['method']==mode
            if mode!='full' and len(h)>1:
                assert h[1:]==runs['full'][:3]
            assert len(h)==4 or h[-1]['parity']
            assert all(not step['parity'] for step in h[:-1])
            rows.append(dict(alpha=trial['alpha'],unit=trial['unit'],method=mode,
                             first_error=int(h[0]['errors']>0),failed=int(h[-1]['errors']>0),
                             retry=int(len(h)>1),rounds=len(h),first_s=h[0]['seconds'],
                             seconds=sum(r['seconds'] for r in h),
                             ldpc_iterations=sum(r['iterations'] for r in h)))
    df = pd.DataFrame(rows)
    df.to_csv('blocks.csv',index=False)
    out = []
    for (a,m),g in df.groupby(['alpha','method']):
        n = len(g)
        row = dict(alpha=a,method=m,n=n,retries=g.retry.sum(),seconds=g.seconds.mean(),
                   first_s=g.first_s.mean(),min_s=g.seconds.min(),max_s=g.seconds.max())
        for key,col in [('first','first_error'),('final','failed')]:
            count = int(g[col].sum())
            ci = binomtest(count,n).proportion_ci()
            row.update({key+'_errors':count,key+'_bler':count/n,key+'_lo':ci.low,key+'_hi':ci.high})
        out.append(row)
    t = pd.DataFrame(out)
    t['speedup'] = t.alpha.map(t[t.method=='full'].set_index('alpha').seconds)/t.seconds
    t.to_csv('summary.csv',index=False)
    print(t[['alpha','method','n','first_errors','final_errors','seconds','speedup']].round(2).to_string(index=False))
    return t

if __name__=='__main__':
    summarize()
