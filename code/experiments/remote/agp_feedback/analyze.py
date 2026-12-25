from pathlib import Path
import json
import pandas as pd
import numpy as np

ref = pd.read_csv('reference.csv').query("method=='agp'").set_index(['alpha','unit']).sort_index()
blocks,rounds=[],[]
for path in sorted(Path('raw').glob('*.json')):
    r = json.loads(path.read_text())
    a,i = r['alpha'],r['unit']
    assert r['seed']==[2849135,round(a*100),i]
    runs = r['runs']
    assert set(runs)=={'agp','damped','min8','expand'}
    old = ref.loc[(a,i)]
    base = runs['agp']
    assert list(old.errors)==[x['errors'] for x in base]
    assert list(old.iterations)==[x['iterations'] for x in base]
    for method,h in runs.items():
        assert h[0]['errors']==base[0]['errors']
        assert len(h)<=4 and (len(h)==4 or h[-1]['checks']==0)
        for j,z in enumerate(h):
            if j:
                assert h[j-1]['checks']>0 and h[j-1]['iterations']==20
                if method=='min8':
                    assert z['smallest']>=8
            triggered=method=='expand' and j>=2 and h[j-1]['checks']>=h[j-2]['checks']
            assert (z['targeted']>0)==triggered
            rounds.append(dict(alpha=a,unit=i,method=method,attempt=j+1,**z))
        blocks.append(dict(alpha=a,unit=i,method=method,rounds=len(h),
                           failed=int(h[-1]['errors']>0),errors=h[-1]['errors'],
                           expanded=int(any(z['targeted']>0 for z in h)),
                           retry=int(len(h)>1),iterations=sum(z['iterations'] for z in h),
                           seconds=sum(z['seconds'] for z in h),first_s=h[0]['seconds'],
                           ldpc_s=sum(z['ldpc'] for z in h)))
df=pd.DataFrame(blocks).sort_values(['alpha','unit','method'])
rh=pd.DataFrame(rounds)
df.to_csv('blocks.csv',index=False)
rh.to_csv('rounds.csv',index=False)
out=[]
for label,part in list(df.groupby('alpha'))+[('all',df)]:
    base=part[part.method=='agp']
    for method,g in part.groupby('method'):
        time=g.seconds.to_numpy()
        ref_time=base.seconds.to_numpy()
        diff=g.failed.to_numpy()-base.failed.to_numpy()
        retry=g[g.retry==1]
        out.append(dict(alpha=label,method=method,n=len(g),failures=g.failed.sum(),bler=g.failed.mean(),
            seconds=time.mean(),saved_pct=100*(1-time.sum()/ref_time.sum()),
            retry_blocks=len(retry),rescued=(retry.failed==0).sum(),extra_rounds=(g['rounds']-1).sum(),
            expanded=g.expanded.sum(),gained=(diff<0).sum(),lost=(diff>0).sum(),
            ldpc_s=g.ldpc_s.mean(),mean_iterations=g.iterations.mean(),
            goodput_bps=(len(g)-g.failed.sum())*10240/time.sum()))
s=pd.DataFrame(out)
s.to_csv('summary.csv',index=False)
print(s.round(3).to_string(index=False))
print(df[df.expanded==1].to_string(index=False))
print(rh[(rh.alpha==1.05)&(rh.unit==0)][['method','attempt','checks','errors','k','targeted']])
if len(df)==144:
    rng=np.random.default_rng(99893)
    idx=(rng.integers(0,6,(10000,6,6))+np.arange(6)[None,:,None]*6).reshape(10000,36)
    for m,g in df.groupby('method'):
        times=g.seconds.to_numpy()[idx].sum(1)
        print(m,'paired 95% interval, time saved %',np.percentile(100*(1-times/ref_time[idx].sum(1)),[2.5,97.5]))
    print('Paired outcome changes')
    print(df.pivot(index=['alpha','unit'],columns='method',values='failed').loc[lambda d:d.nunique(axis=1)>1])
