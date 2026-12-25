"""Matched outcome and timing analysis with stratified, paired resampling."""
import csv
import json
import math
from collections import Counter
from itertools import combinations
import numpy as np
from .run import (ROOT,RAW,ORDERS,CELLS,METHODS,COUNT,TOL,protocol,path,validate)
from estimator_pilot.analyze import exact_p,bounds


def write(name,records):
    with (ROOT/name).open('w',newline='') as out:
        keys=list(dict.fromkeys(k for row in records for k in row))
        w=csv.DictWriter(out,fieldnames=keys)
        w.writeheader()
        w.writerows(records)


def load():
    assert json.loads((ROOT/'protocol.json').read_text())==protocol()
    assert len(list(RAW.glob('*.json')))==len(CELLS)*COUNT
    ids=set()
    blocks={}
    rounds=[]
    for r,a in CELLS:
        seq=Counter()
        for i in range(COUNT):
            key=(r,a,i)
            d=json.loads(path(key).read_text())
            validate(key,d)
            assert d['observations'] not in ids
            ids.add(d['observations'])
            seq[tuple(d['order'])]+=1
            assert all(-1e-10<=g<=TOL for n,g in d['solvers']['GLS'])
            for m,h in d['paths'].items():
                ident=dict(r=r,alpha=a/100,index=i,method=m)
                for j,t in enumerate(h):
                    assert t['seconds']>=t['app']+t['prep']+t['ldpc']+t['feedback']-1e-8
                    rounds.append(dict(**ident,round=j+1,**t))
                err=h[-1]['errors']
                total=math.fsum(t['seconds'] for t in h)
                blocks[*key,m]=dict(**ident,order=d['order'].index(m)+1,
                    digest=d['observations'],failed=int(err>0),errors=err,parity=h[-1]['ok'],
                    undetected=int(err>0 and h[-1]['ok']),seconds=total,
                    rounds=len(h),iterations=sum(t['it'] for t in h),first_s=h[0]['seconds'],
                    retry_s=total-h[0]['seconds'],first_prep_s=h[0]['prep'],
                    initial_k=h[0]['candidates']/2048,initial_miss=h[0]['excluded']/2048,
                    **{k+'_s':sum(t[k] for t in h) for k in ('prep','app','ldpc','feedback')})
        assert seq==Counter(ORDERS)
    write('blocks.csv',list(blocks.values()))
    write('rounds.csv',rounds)
    print(len(ids),'matched inputs',len(blocks),'decodes',len(rounds),'rounds')
    return blocks


def analyze():
    saved=load()
    rng=np.random.default_rng(387043)
    rows=[]
    paired=[]
    groups=[(r,a/100,[(r,a)]) for r,a in CELLS]+[(r,'both',[c for c in CELLS if c[0]==r])
            for r in (50,100)]+[('both','all',list(CELLS))]
    for depth,alpha,cells in groups:
        draw=np.hstack([j*COUNT+rng.integers(COUNT,size=(10000,COUNT))
                        for j in range(len(cells))])
        paths={}
        for m in METHODS:
            b=[saved[r,a,i,m] for r,a in cells for i in range(COUNT)]
            def vals(k): return np.array([x[k] for x in b])
            n=len(b)
            paths[m]=(vals('seconds'),vals('failed'))
            k=int(vals('failed').sum())
            lo,hi=bounds(k,n) if len(cells)==1 else ('','')
            row=dict(r=depth,alpha=alpha,method=m,blocks=n,failures=k,bler=k/n,
                lower95=lo,upper95=hi,total_s=math.fsum(vals('seconds')),mean_s=vals('seconds').mean(),
                undetected=int(vals('undetected').sum()),retried=int((vals('rounds')>1).sum()),
                mean_rounds=vals('rounds').mean(),mean_ldpc_iterations=vals('iterations').mean(),
                mean_initial_candidates=vals('initial_k').mean(),initial_miss_rate=vals('initial_miss').mean())
            for col in ('first_prep_s','prep_s','app_s','ldpc_s','feedback_s','first_s','retry_s'):
                row[col]=math.fsum(vals(col))
            rows.append(row)
            print(depth,alpha,m,k,n,*(round(row[z],3) for z in ('total_s','prep_s',
                  'first_prep_s','mean_rounds','mean_initial_candidates','initial_miss_rate')))
        for base,m in combinations(METHODS,2):
            before,old=paths[base]
            after,new=paths[m]
            gain=int((old>new).sum());loss=int((old<new).sum())
            low,high=np.quantile(after[draw].sum(1)/before[draw].sum(1),[.025,.975])
            paired.append(dict(r=depth,alpha=alpha,method=m,baseline=base,blocks=n,
                time_ratio=after.sum()/before.sum(),lower95=low,upper95=high,
                delta_bler=(new-old).mean(),rescued=gain,lost=loss,
                exact_p=exact_p(gain,loss),faster=int((after<before).sum())))
    write('summary.csv',rows)
    write('paired.csv',paired)


if __name__=='__main__':analyze()
