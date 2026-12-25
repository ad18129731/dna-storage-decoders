"""Paired block analysis and 95% intervals. Do not select a subset by finish time."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import argparse
OUT=Path('results')
OUT.mkdir(exist_ok=True)
METHODS=['Full','Damped','AGP']
def load(count):
    rows=[]
    rounds=[]
    for a in [105,110,115,120,125,130,135]:
        for i in range(count):
            path=Path('raw')/f'{a}_{i:05}.json'
            r=json.loads(path.read_text())
            assert r['seed']==[7160453,a,i] and r['alpha']==a/100 and r['unit']==i
            assert r['runs']['Full'][0]==r['runs']['Damped'][0]
            for m in METHODS:
                h=r['runs'][m]
                assert 1<=len(h)<=20 and (len(h)==20 or h[-1]['parity'])
                for j,z in enumerate(h,1):
                    assert 1<=z['it']<=20 and (z['parity'] or z['it']==20)
                    assert not z['parity'] or j==len(h)
                    assert z['parity'] or z['errors']>0
                    assert np.isclose(z['seconds'],z['app']+z['prep']+z['ldpc'])
                    assert m=='AGP' or z['candidates']==256
                    rounds.append(dict(alpha=a/100,block=i,method=m,attempt=j,**z))
                row=dict(alpha=a/100,block=i,method=m,threshold=r['cut'],failed=int(h[-1]['errors']>0),
                         undetected=int(h[-1]['errors']>0 and h[-1]['parity']),
                         retry=int(len(h)>1),rounds=len(h),first_s=h[0]['seconds'],
                         first_error=int(h[0]['errors']>0),first_k=h[0]['candidates'],
                         failed4=int(h[min(3,len(h)-1)]['errors']>0),
                         time4=sum(z['seconds'] for z in h[:4]))
                for k in ('app','prep','ldpc','seconds','it'):
                    row[k]=sum(z[k] for z in h)
                rows.append(row)
    pd.DataFrame(rounds).to_csv(OUT/'rounds.csv',index=False)
    d=pd.DataFrame(rows)
    d.to_csv(OUT/'blocks.csv',index=False)
    return d

def analyze(d):
    rng=np.random.default_rng(82369)
    records=[]
    comparisons=[]
    for a,g in list(d.groupby('alpha'))+[('pooled',d)]:
        data=[g[g.method==m].sort_values(['alpha','block']).reset_index(drop=True) for m in METHODS]
        n=len(data[0])
        # Joint resampling preserves decoder pairing and equal weighting of the cells.
        strata=data[0].groupby('alpha').indices
        ids=np.hstack([rng.choice(v,(5000,len(v))) for v in strata.values()])
        boot=[]
        for m,b in zip(METHODS,data):
            t=b.seconds.to_numpy()
            bt=t[ids].mean(1)
            boot.append(bt)
            lo,hi=np.quantile(bt,[.025,.975])
            errors=int(b.failed.sum())
            ci=binomtest(errors,n).proportion_ci() if a!='pooled' else None
            rec=dict(alpha=a,method=m,n=n,errors=errors,bler=errors/n,
                bler_lo=ci.low if ci else None,bler_hi=ci.high if ci else None,
                mean_s=t.mean(),time_lo=lo,time_hi=hi,median_s=np.median(t),p95_s=np.quantile(t,.95),
                retries=b.retry.sum(),initial_errors=b.first_error.sum(),undetected=b.undetected.sum(),
                errors4=b.failed4.sum(),mean4_s=b.time4.mean(),goodput=(n-errors)*10240/t.sum(),
                **{k:b[k].mean() for k in ['rounds','it','prep','app','ldpc','first_s','first_k']})
            records.append(rec)
        for u,v in [(0,2),(1,2),(0,1)]:
            base,test=data[u],data[v]
            assert (base[['alpha','block']]==test[['alpha','block']]).all().all()
            diff=test.failed.to_numpy()-base.failed.to_numpy()
            gain=int((diff<0).sum())
            loss=int((diff>0).sum())
            ratio=base.seconds.sum()/test.seconds.sum()
            lo,hi=np.quantile(boot[u]/boot[v],[.025,.975])
            comparisons.append(dict(alpha=a,baseline=METHODS[u],method=METHODS[v],n=n,
                       speedup=ratio,speed_lo=lo,speed_hi=hi,saved_pct=100*(1-1/ratio),
                       gained=gain,lost=loss,delta_bler=diff.mean(),
                       exact_p=binomtest(gain,gain+loss).pvalue if gain+loss else 1.,
                       half_count=(test.seconds<=.5*base.seconds).sum()))
    t=pd.DataFrame(records)
    c=pd.DataFrame(comparisons)
    t.to_csv(OUT/'summary.csv',index=False)
    c.to_csv(OUT/'paired.csv',index=False)
    print(t[['alpha','method','n','errors','bler','mean_s','retries','errors4','rounds','goodput']].round(4).to_string(index=False))
    print(c[c.method=='AGP'].round(4).to_string(index=False))
    print('Undetected',d.undetected.sum())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--count',type=int,default=200)
    analyze(load(p.parse_args().count))
