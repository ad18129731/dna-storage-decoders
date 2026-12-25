"""Validate completed blocks and produce paired comparisons without pooling the old sweep."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest,beta
import sys
out=Path('results')
out.mkdir(exist_ok=True)
partial='--progress' in sys.argv
ref=pd.read_csv('previous.csv').set_index(['alpha','unit','method']).sort_index()
rows,rounds=[],[]
for path in sorted(Path('raw').glob('*/*.json')):
    r=json.loads(path.read_text())
    stage,a,i=r['stage'],r['alpha'],r['unit']
    assert r['seed']==[2849135 if stage=='sweep' else 8937221,round(100*a),i]
    assert len(r['runs'])==dict(matched=6,sweep=4,extra=1)[stage]
    for name,h in r['runs'].items():
        mode,w=name.split('_')
        assert 1<=len(h)<=4 and (h[-1]['parity'] or len(h)==4)
        assert h[0]==r['runs'][mode+'_0.5'][0]
        if stage=='sweep' and w in ('1.0','0.5'):
            old=ref.loc[(a,i,'agp' if w=='1.0' else 'damped')]
            for k in ('iterations','errors','excluded'):
                assert list(old[k])==[z[k] for z in h],(path,k,name)
        key=dict(stage=stage,alpha=a,unit=i,method=name,weight=float(w),decoder=mode)
        for j,z in enumerate(h,1):
            assert z['method']==mode and np.isclose(z['seconds'],z['prep']+z['app']+z['ldpc'])
            assert z['parity'] or z['iterations']==20
            assert not z['parity'] or j==len(h)
            assert z['errors']>0 or z['parity']
            rounds.append({**z,**key,'round':j})
        rows.append(dict(**key,failed=int(h[-1]['errors']>0),undetected=int(h[-1]['parity'] and h[-1]['errors']>0),
                    residual=h[-1]['errors'],retry=int(len(h)>1),rescued=int(len(h)>1 and not h[-1]['errors']),
                    rounds=len(h),first_s=h[0]['seconds'],first_k=h[0]['k'],first_excluded=h[0]['excluded'],
                    **{k:sum(z[k] for z in h) for k in ['prep','app','ldpc','seconds','iterations']}))
df=pd.DataFrame(rows)
if df.empty:
    sys.exit('No complete blocks')
assert not df.duplicated(['alpha','unit','method', 'stage']).any()
donly=df[(df.stage!='sweep')&(df.method=='agp_0.5')]
assert not donly.duplicated(['alpha','unit']).any()
if not partial:
    assert len(df)==684 and len(donly)==180 and df.undetected.sum()>=0
    assert (donly.groupby('alpha').size()==30).all()
    assert (df[df.stage=='matched'].groupby(['method','alpha']).size()==12).all()
    assert (df[df.stage=='sweep'].groupby(['method','alpha']).size()==6).all()
df.to_csv(out/'blocks.csv',index=False)
pd.DataFrame(rounds).to_csv(out/'rounds.csv',index=False)
rng=np.random.default_rng(9123)
summaries=[]
comparisons=[]
for section,part in [('matched',df[df.stage=='matched']),('sweep',df[df.stage=='sweep']),('validation',donly)]:
    if part.empty:
        continue
    for label,cell in list(part.groupby('alpha'))+[('pooled',part)]:
        pairs=cell.pivot(index=['alpha','unit'],columns='method',values=['seconds','failed'])
        assert not pairs.isna().any().any()
        for m,g in cell.groupby('method'):
            n=len(g)
            errors=int(g.failed.sum())
            ci=binomtest(errors,n).proportion_ci() if label!='pooled' else None
            summaries.append(dict(section=section,alpha=label,method=m,n=n,errors=errors,bler=errors/n,
                lo=ci.low if ci else None,hi=ci.high if ci else None,
                retries=g.retry.sum(),recovered=g.rescued.sum(),undetected=g.undetected.sum(),
                goodput=(n-errors)*10240/g.seconds.sum(),
                **{k:g[k].mean() for k in ('seconds','app','ldpc','prep','iterations','rounds','first_s','first_k','first_excluded')}))
        if section=='validation':
            continue
        # Resample paired units within error scale. The 6 scales have fixed weights.
        strata=pairs.groupby(level=0).indices
        ids=np.hstack([rng.choice(v,(5000,len(v))) for v in strata.values()])
        for m in pairs.seconds.columns:
            if m=='agp_0.5':
                continue
            t=pairs.seconds['agp_0.5'].values
            base=pairs.seconds[m].values
            diff=pairs.failed['agp_0.5'].values-pairs.failed[m].values
            better=int((diff<0).sum())
            worse=int((diff>0).sum())
            lo,hi=np.quantile(base[ids].sum(1)/t[ids].sum(1),[.025,.975])
            comparisons.append(dict(section=section,alpha=label,baseline=m,n=len(t),speedup=base.sum()/t.sum(),
                  speed_lo=lo,speed_hi=hi,saved_pct=100*(1-t.sum()/base.sum()),half_count=(t<=base/2).sum(),
                  gained=better,lost=worse,delta_bler=diff.mean(),
                  paired_p=binomtest(better,better+worse).pvalue if better+worse else 1.))
s=pd.DataFrame(summaries)
c=pd.DataFrame(comparisons)
s.to_csv(out/'summary.csv',index=False)
c.to_csv(out/'paired.csv',index=False)
print(s[s.alpha=='pooled'][['section','method','n','errors','bler','retries','recovered','seconds','goodput']].round(3).to_string(index=False))
if not c.empty:
    print(c[c.alpha=='pooled'].round(4).to_string(index=False))
print('Undetected errors',df.undetected.sum())
