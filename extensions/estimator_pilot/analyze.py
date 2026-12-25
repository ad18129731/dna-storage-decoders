"""Aggregate complete matched blocks, including failed and undetected outcomes."""
import math
import csv
import json
from collections import Counter
import numpy as np
from .run import (RAW, ROOT, ORDERS, CELLS, METHODS, COUNT, LIMIT, TOL,
                  reference, protocol, path, validate)


def save_csv(name,rows):
    with (ROOT/name).open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def exact_p(gain,loss):
    n=gain+loss
    return min(1.,2*sum(math.comb(n,j) for j in range(min(gain,loss)+1))/2**n)


def bounds(k,n):
    # Pointwise Clopper-Pearson interval by binomial CDF inversion.
    def solve(j,target):
        lo,hi=0.,1.
        for _ in range(65):
            p=(lo+hi)/2
            cdf=math.fsum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(j+1))
            if cdf>target:lo=p
            else:hi=p
        return (lo+hi)/2
    return (0. if not k else solve(k-1,.975),1. if k==n else solve(k,.025))


def read_all():
    assert protocol()==json.loads((ROOT/'protocol.json').read_text())
    assert len(list(RAW.glob('*.json')))==COUNT*len(CELLS)
    ref=reference()
    saved={}
    trajectories=[]
    fits=[]
    identities=set()
    for r,a in CELLS:
        sequence=Counter()
        for i in range(COUNT):
            key=(r,a,i)
            d=json.loads(path(key).read_text())
            validate(key,d,ref)
            assert d['observations'] not in identities
            identities.add(d['observations'])
            sequence[tuple(d['order'])]+=1
            for m in METHODS:
                h=d['paths'][m]
                sols=d['solvers'].get(m,[])
                assert len(sols)==(0 if m=='Ridge' else 16)
                for j,(n,gap) in enumerate(sols):
                    assert 1<=n<=LIMIT and math.isfinite(gap) and gap>=-1e-9
                    fits.append(dict(r=r,alpha=a/100,index=i,method=m,word=j,steps=n,gap=gap,
                                     converged=int(gap<=TOL)))
                for rd,t in enumerate(h,1):
                    assert 0<t['prep']+t['ldpc']+t['app']<=t['seconds']+1e-8
                    trajectories.append(dict(r=r,alpha=a/100,index=i,method=m,round=rd,**t))
                err=h[-1]['errors']
                total=math.fsum(t['seconds'] for t in h)
                assert len(h)==20 or h[-1]['ok']
                saved[r,a,i,m]=dict(r=r,alpha=a/100,index=i,method=m,
                    order=d['order'].index(m)+1,observation_sha256=d['observations'],
                    failed=int(err>0),errors=err,parity=h[-1]['ok'],
                    undetected=int(err>0 and h[-1]['ok']),seconds=total,
                    rounds=len(h),iterations=sum(t['it'] for t in h),first_s=h[0]['seconds'],
                    retry_s=total-h[0]['seconds'],prep_s=sum(t['prep'] for t in h),
                    app_s=sum(t['app'] for t in h),ldpc_s=sum(t['ldpc'] for t in h),
                    feedback_s=sum(t['feedback'] for t in h),initial_k=h[0]['candidates']/2048,
                    initial_excluded=h[0]['excluded'],initial_symbol_errors=h[0]['inner_errors'])
        assert sequence==Counter({o:COUNT//6 for o in ORDERS})
    save_csv('blocks.csv',list(saved.values()))
    save_csv('rounds.csv',trajectories)
    save_csv('fits.csv',fits)
    print('Matched blocks',len(identities),'decodes',len(saved),'rounds',len(trajectories),
          'solver fits',len(fits),'over tolerance',sum(1-z['converged'] for z in fits),
          'largest gap',max(z['gap'] for z in fits))
    return saved


def analyze():
    saved=read_all()
    rng=np.random.default_rng(104245)
    summary=[]
    paired=[]
    groups=[(r,a/100,[(r,a)]) for r,a in CELLS]+[(r,'both',[c for c in CELLS if c[0]==r])
                for r in (50,100)]+[('both','all',list(CELLS))]
    for depth,alpha,cells in groups:
        # Reuse the same paired bootstrap indices, stratified by operating point.
        draws=np.hstack([j*COUNT+rng.integers(COUNT,size=(10000,COUNT))
                         for j,_ in enumerate(cells)])
        for m in METHODS:
            rows=[saved[r,a,i,m] for r,a in cells for i in range(COUNT)]
            n=len(rows)
            def values(name):return np.array([b[name] for b in rows])
            fail=values('failed')
            seconds=values('seconds')
            k=int(fail.sum())
            lo,hi=bounds(k,n) if len(cells)==1 else ('','')
            row=dict(r=depth,alpha=alpha,method=m,blocks=n,failures=k,bler=k/n,
                     lower95=lo,upper95=hi,total_s=math.fsum(seconds),mean_s=seconds.mean(),
                     undetected=int(values('undetected').sum()),retried=int((values('rounds')>1).sum()),
                     mean_rounds=values('rounds').mean(),mean_ldpc_iterations=values('iterations').mean(),
                     mean_initial_candidates=values('initial_k').mean(),
                     initial_miss_rate=values('initial_excluded').mean()/2048)
            for field in ('prep_s','app_s','ldpc_s','feedback_s','first_s','retry_s'):
                row[field]=math.fsum(values(field))
            summary.append(row)
            print(depth,alpha,m,k,n,*(round(row[f],3) for f in ('total_s','mean_s','mean_rounds',
                    'mean_initial_candidates','initial_miss_rate','prep_s','retry_s')))
            if m=='Ridge':
                baseline=seconds
                before=fail
            else:
                ratios=seconds[draws].sum(1)/baseline[draws].sum(1)
                l,h=np.quantile(ratios,[.025,.975])
                rescued=int((before>fail).sum()); lost=int((before<fail).sum())
                paired.append(dict(r=depth,alpha=alpha,method=m,baseline='Ridge',blocks=n,
                         time_ratio=seconds.sum()/baseline.sum(),ci_low=l,ci_high=h,
                         delta_bler=(fail-before).mean(),rescued=rescued,lost=lost,
                         exact_p=exact_p(rescued,lost),faster=int((seconds<baseline).sum())))
    save_csv('summary.csv',summary)
    save_csv('paired.csv',paired)

if __name__=='__main__':
    analyze()
