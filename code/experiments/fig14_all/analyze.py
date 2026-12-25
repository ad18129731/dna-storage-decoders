"""Assemble the exact Figure 14 grid and the extended r=100 measurements."""
import csv
import math
import json
from collections import Counter
from itertools import combinations
from statistics import median
from functools import lru_cache

from . import ROOT, DEPTHS, LOW, HIGH, METHODS, PAPER, TRIALS
from . import low, run
from posterior_waterfall.analyze import read_data, mcnemar
from posterior_suite.analyze import interval
import numpy as np

bounds = lru_cache(None)(interval)


def read(file):
    with (ROOT/file).open(newline='') as f:
        return list(csv.DictReader(f))


def write(file,rows):
    dest=ROOT/file
    tmp=dest.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(dest)


def record(depth,a,i,method,t,n,it,e,ok,fe,fi,source):
    assert 0<=i<TRIALS and method in METHODS and math.isfinite(t) and t>0
    assert n<=20 and 20*(n-1)<it<=20*n and 1<=fi<=20
    assert (ok or (it==400 and e>0)) and 0<=e<=2048
    return dict(r=depth,alpha=a/100,index=i,method=method,seconds=t,rounds=n,iterations=it,
                errors=e,syndrome_zero=ok,first_errors=fe,first_iterations=fi,
                failed=int(e>0),undetected=int(e>0 and ok),published_grid=int(a in PAPER[depth]),
                source=source,feedback='posterior',matrix_seed=0)


def hundred():
    assert low.manifest()==json.loads((ROOT/'protocol100.json').read_text())
    out=[]
    for b in read_data():
        assert b['a100'] in HIGH
        out.append(record(100,b['a100'],b['index'],b['method'],b['seconds'],b['rounds'],b['iterations'],
                          b['errors'],b['syndrome_zero'],b['first_errors'],b['first_iterations'],'waterfall'))
    assert len(out)==2800
    assert len(list(low.DIR.glob('*.json')))==len(LOW)*TRIALS
    for a in LOW:
        rotations=Counter()
        cuts=set()
        for i in range(TRIALS):
            d=json.loads(low.path((a,i)).read_text())
            low.validate((a,i),d)
            cuts.add(d['threshold'])
            for _,_,position,m,*v in d['rows']:
                rotations[m,position]+=1
                out.append(record(100,a,i,m,*v,'low100'))
        assert len(cuts)==1 and len(rotations)==16 and set(rotations.values())=={25}
    return out


def shallow():
    assert run.protocol()==json.loads((ROOT/'protocol_shallow.json').read_text())
    assert len(list(run.RAW.glob('*.json')))==len(run.CELLS)*TRIALS
    out=[]
    for r,a in run.CELLS:
        cuts=set()
        for i in range(TRIALS):
            key=r,a,i
            d=json.loads(run.path(key).read_text())
            run.validate(key,d)
            cuts.add(d['threshold'])
            for m,h in d['paths'].items():
                out.append(record(r,a,i,m,math.fsum(s['seconds'] for s in h),len(h),
                                  sum(s['iterations'] for s in h),h[-1]['errors'],h[-1]['parity'],
                                  h[0]['errors'],h[0]['iterations'],'shared_initial'))
        assert len(cuts)==1
    return out


def stats(subset,tag,depth,alpha,ref):
    data={m:[b for b in subset if b['method']==m] for m in METHODS}
    n=len(data['AGP'])
    ids=[(b['r'],b['alpha'],b['index']) for b in data['AGP']]
    assert len(set(ids))==n
    totals,errors={},{}
    summaries=[]
    if n==TRIALS:
        # Paired resampling within a fixed depth and error scale.
        rng=np.random.default_rng([90218,depth,round(100*alpha)])
        draw=rng.integers(0,n,(5000,n))
    for m,records in data.items():
        assert [(b['r'],b['alpha'],b['index']) for b in records]==ids
        errors[m]={key for key,b in zip(ids,records) if b['failed']}
        k=len(errors[m])
        lo,hi=bounds(n,k) if n==TRIALS else ('','')
        times=[b['seconds'] for b in records]
        totals[m]=math.fsum(times)
        time_bounds=np.quantile(np.asarray(times)[draw].mean(axis=1),[.025,.975]) if n==TRIALS else ('','')
        summaries.append(dict(group=tag,r=depth,alpha=alpha,method=m,blocks=n,failures=k,bler=k/n,
                   low95=lo,high95=hi,paper_full_bler_approx=ref,total_s=totals[m],mean_s=totals[m]/n,
                   mean_s_low95=time_bounds[0],mean_s_high95=time_bounds[1],
                   median_s=median(times),speedup_vs_full=totals['Full APP']/totals[m],
                   mean_rounds=sum(b['rounds'] for b in records)/n,
                   mean_iterations=sum(b['iterations'] for b in records)/n,
                   undetected=sum(b['undetected'] for b in records)))
    paired=[]
    for u,v in combinations(METHODS,2):
        g=len(errors[u]-errors[v])
        l=len(errors[v]-errors[u])
        paired.append(dict(group=tag,r=depth,alpha=alpha,baseline=u,alternative=v,
                     blocks=n,rescued=g,lost=l,delta_bler=(l-g)/n,mcnemar_p=mcnemar(g,l),
                     speedup=totals[u]/totals[v]))
    return summaries,paired


def assemble(data,depths):
    data=sorted(data,key=lambda row:(row['r'],row['alpha'],row['index'],METHODS.index(row['method'])))
    refs={(int(v['r']),round(100*float(v['alpha']))):float(v['paper_bler_approx']) for v in read('reference.csv')}
    assert set(refs)=={(r,a) for r in DEPTHS for a in PAPER[r]}
    summaries=[]; paired=[]; totals=[]
    for r in depths:
        for a in (LOW+HIGH if r==100 else PAPER[r]):
            sub=[row for row in data if row['r']==r and row['alpha']==a/100]
            assert len(sub)==4*TRIALS
            s,p=stats(sub,'published' if a in PAPER[r] else 'extra',r,a/100,refs.get((r,a),''))
            summaries.extend(s)
            paired.extend(p)
    grid=[b for b in data if b['published_grid']]
    overall=[('published',r,[b for b in grid if b['r']==r]) for r in depths]
    if len(depths)>1:
        overall.append(('published','all',grid))
    for tag,alphas in [('new_low100',LOW),('below_090',tuple(a for a in LOW if a<90)),('all100',LOW+HIGH)]:
        overall.append((tag,100,[b for b in data if b['r']==100 and round(100*b['alpha']) in alphas]))
    for tag,depth,sub in overall:
        s,p=stats(sub,tag,depth,'all',None)
        totals.extend(s)
        paired.extend(p)
    return data,summaries,totals,paired


def main():
    if not __debug__: raise RuntimeError('Enable validation')
    data,sums,totals,paired=assemble(hundred()+shallow(),DEPTHS)
    assert len(data)==23600 and sum(b['published_grid'] for b in data)==18400
    assert len(sums)==236 and len(totals)==40
    for name,rows in [('blocks',data),('summary',sums),('totals',totals),('paired',paired)]:
        write(name+'.csv',rows)
    write('r100.csv',[row for row in sums if row['r']==100])
    print('Verified 59 cells, 100 matched blocks each. 46 match published points.')
    for row in totals:
        if row['r'] in (100,'all'):
            print(row['group'],row['r'],row['method'],row['failures'],row['blocks'],round(row['total_s'],2))


if __name__=='__main__': main()
