"""Matched comparisons on held-out blocks only. Never tune from this file."""
import json
from collections import defaultdict
from statistics import mean
import math
import numpy as np

from posterior_suite.analyze import interval
from posterior_waterfall.analyze import mcnemar
from . import screen as sc
from . import validate as v
from .select import write,select

ROOT=sc.ROOT
BOOT=5000


def baseline_data():
    assert __debug__
    expected=select()[0]
    assert all(1<=row['rank']<=16 for row in expected)
    with (ROOT/'screen.csv').open() as f:
        import csv
        assert list(csv.DictReader(f))==[{k:str(x) for k,x in row.items()} for row in expected]
    sig=v.protocol()
    assert json.loads((v.DATA/'protocol.json').read_text())==sig
    jobs=v.jobs()
    assert len(jobs)==len(set(jobs))==1160 and min(i for r,a,i in jobs)>=100
    assert set(v.DATA.glob('*-*-*.json'))=={sc.path(v.DATA,k) for k in jobs}
    assert not set(jobs)&set(sc.keys())
    cases={}
    for key in sorted(jobs):
        d=json.loads(sc.path(v.DATA,key).read_text())
        v.check(key,d)
        r,a,i=key
        cuts=sc.cutoffs(r,a)
        for p in v.order(key):
            assert d['cuts'][v.keyname(p)]==([cuts[u] for u in p] if p else [None,None])
        cases[key]=d
    for r,a in sc.GRID:
        n=v.HARD_N if a==sc.PAPER[r][-1] else v.PER_SCALE
        assert {i for rr,aa,i in cases if (r,a)==(rr,aa)}==set(range(v.START,v.START+n))
    return cases


def flatten(d,label):
    r,a,i=d['key']
    h=d['paths'][label]
    return dict(r=r,alpha=f'{a/100:.2f}',index=i,policy=label,order=list(d['paths']).index(label)+1,
                balanced_grid=int(i<v.START+v.PER_SCALE),largest_alpha=int(a==sc.PAPER[r][-1]),
                seconds=sum(u['seconds'] for u in h),failed=int(h[-1]['errors']>0),
                wrong_symbols=h[-1]['errors'],parity=h[-1]['ok'],
                undetected=int(h[-1]['ok'] and h[-1]['errors']>0),
                rounds=len(h),iterations=sum(u['it'] for u in h),first_errors=h[0]['errors'],
                first_excluded=h[0]['excluded'],first_candidates=h[0]['candidates']/2048,
                first_s=h[0]['seconds'],retry_s=sum(u['seconds'] for u in h[1:]),
                **{k+'_s':sum(u[k] for u in h) for k in ('prep','ldpc','app','feedback')})


def summarize_rows(cohort,settings,blocks,boot):
    n=len(cohort)
    labels=v.LABELS
    methods=[[blocks[k,v.keyname(v.arms(k[0])[m])] for k in cohort] for m in labels]
    runtime=np.array([[b['seconds'] for b in group] for group in methods])
    fails=np.array([[b['failed'] for b in group] for group in methods])
    resampled=sum((boot[k] for k in set((r,a,i>=v.START+v.PER_SCALE) for r,a,i in cohort)))
    summaries=[]
    pairs=[]
    for j,label in enumerate(labels):
        group=methods[j]
        r=settings['r']
        code=v.keyname(v.arms(r)[label]) if r!='all' else 'by depth'
        count=int(fails[j].sum())
        bounds=interval(n,count) if settings['alpha'] else ('','')
        fields=('rounds','iterations','first_excluded','first_candidates','first_errors')
        sums=('first_s','retry_s','prep_s','app_s','ldpc_s','feedback_s')
        t=float(runtime[j].sum())
        summaries.append(dict(**settings,method=label,policy=code,blocks=n,failures=count,
                 bler=count/n,bler_low95=bounds[0],bler_high95=bounds[1],
                 total_seconds=t,mean_seconds=t/n,undetected=sum(b['undetected'] for b in group),
                 retry_blocks=sum(b['rounds']>1 for b in group),
                 **{'mean_'+k:mean(b[k] for b in group) for k in fields},
                 **{'total_'+k:sum(b[k] for b in group) for k in sums}))
        for b,base in enumerate(labels):
            if j==b or (base not in ('Q97','D-APP') and label!='Selected'):continue
            ratio=resampled[:,j]/resampled[:,b]
            lo,hi=np.quantile(ratio,[.025,.975])
            gain=int((fails[b]>fails[j]).sum())
            loss=int((fails[b]<fails[j]).sum())
            assert gain-loss==int(fails[b].sum())-count
            target_iterations=sum(row['iterations'] for row in group)
            ref_iterations=sum(row['iterations'] for row in methods[b])
            pairs.append(dict(**settings,baseline=base,method=label,blocks=n,baseline_failures=int(fails[b].sum()),
                      method_failures=count,rescued=gain,lost=loss,both_failed=int((fails[j]*fails[b]).sum()),
                      bler_change=(loss-gain)/n,mcnemar_p=mcnemar(gain,loss),
                      time_ratio=t/runtime[b].sum(),ratio_low95=lo,ratio_high95=hi,
                      median_per_block_time_ratio=np.median(runtime[j]/runtime[b]),
                      faster_blocks=int((runtime[j]<runtime[b]).sum()),ldpc_iteration_ratio=target_iterations/ref_iterations))
    return summaries,pairs


def analyze(cases):
    blocks={(k,m):flatten(d,m) for k,d in cases.items() for m in d['paths']}
    cohorts=defaultdict(list)
    strata=defaultdict(list)
    for k in cases:
        r,a,i=k
        strata[r,a,i>=v.START+v.PER_SCALE].append(k)
        for level in (r,'all'):
            cohorts[level,'all',''].append(k)
            if i<v.START+v.PER_SCALE:cohorts[level,'balanced',''].append(k)
            if a==sc.PAPER[r][-1]:
                cohorts[level,'peak',f'{a/100:.2f}' if level!='all' else ''].append(k)
        if a!=sc.PAPER[r][-1]:cohorts[r,'scale',f'{a/100:.2f}'].append(k)
    # Preserve both depth and alpha as well as the boundary between balanced and extra samples.
    draws={}
    for z,keys in strata.items():
        r,a,extra=z
        rng=np.random.default_rng([81632,r,a,int(extra)])
        n=len(keys)
        mat=np.array([[blocks[k,v.keyname(v.arms(r)[m])]['seconds'] for m in v.LABELS] for k in keys])
        draws[z]=rng.multinomial(n,[1/n]*n,size=BOOT)@mat
    summary=[]
    pairs=[]
    for (r,group,a),keys in cohorts.items():
        desc=dict(r=r,group=group,alpha=a)
        sm,cmp=summarize_rows(keys,desc,blocks,draws)
        summary+=sm
        pairs+=cmp
    cuts=[]
    for r,a in sc.GRID:
        c=sc.cutoffs(r,a)
        for m,p in v.arms(r).items():
            if p:
                cuts.append(dict(r=r,alpha=f'{a/100:.2f}',method=m,policy=v.keyname(p),
                      first_q=p[0]/10,retry_q=p[1]/10,first_cut=c[p[0]],retry_cut=c[p[1]],
                      first_min_weight=math.exp(-c[p[0]]),retry_min_weight=math.exp(-c[p[1]])))
    for name,table in [('blocks.csv',list(blocks.values())),('summary.csv',summary),
                       ('paired.csv',pairs),('cutoffs.csv',cuts)]:
        write(name,table)
        print(name,len(table))
    for row in summary:
        if row['group']=='all' and row['method'] in ('Selected','D-APP','Q97','Adaptive'):
            print(row['r'],row['method'],row['policy'],row['blocks'],row['failures'],round(row['total_seconds'],2))


if __name__=='__main__':analyze(baseline_data())
