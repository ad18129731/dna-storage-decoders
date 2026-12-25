"""Tabulate finished paired simulations with uncertainty and without postselection pooling."""
import csv
import json
import math
import sys
from itertools import combinations
from collections import defaultdict,Counter
import numpy as np
from .run import ROOT,signature,tasks,path,validate,METHODS,design
from channel_mismatch.analyze import interval


def write(file,rows):
    with (ROOT/file).open('w',newline='') as stream:
        out=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for x in rows for k in x)))
        out.writeheader()
        out.writerows(rows)


def read(file):
    with (ROOT/file).open() as f:return list(csv.DictReader(f))


def unpack(phase,digests):
    assert json.loads((ROOT/phase/'protocol.json').read_text())==signature(phase)
    plan=tasks(phase)
    assert len(list((ROOT/phase/'raw').glob('*.json')))==len(plan)
    rows=[]
    trace=[]
    for key in plan:
        _,r,a,index,i,grid=key
        d=json.loads(path(key).read_text())
        validate(key,d)
        assert d['digest'] not in digests
        digests.add(d['digest'])
        assert len(grid)*2==len(set((z['b'],z['method']) for z in d['results']))
        for pos,t in enumerate(d['results']):
            tag=dict(phase=phase,r=r,alpha=a/100,block=index,method=t['method'],beta=t['b']/1000)
            h=t['rounds']
            for j,v in enumerate(h,1):trace.append(dict(**tag,step=j,**v))
            start=h[0]
            last=h[-1]
            secs=math.fsum(x['seconds'] for x in h)
            rows.append(dict(**tag,digest=d['digest'],slot=pos+1,fail=int(last['errors']>0),
                        undetected=int(last['errors']>0 and last['ok']),errors=last['errors'],
                        rounds=len(h),iterations=sum(x['it'] for x in h),seconds=secs,
                        first_s=start['seconds'],retry_s=secs-start['seconds'],
                        first_decoded_errors=start['errors'],first_inner_errors=start['inner_errors'],
                        first_nll=start['nll'],first_candidates=start['candidates']/2048,
                        first_excluded=start['excluded']/2048,
                        **{k+'_s':math.fsum(u[k] for u in h) for k in ('prep','app','feedback','ldpc')}))
    write(phase+'/blocks.csv',rows)
    write(phase+'/rounds.csv',trace)
    print(phase,len(plan),'blocks',len(rows),'decodes',len(trace),'rounds',
          sum(v['undetected'] for v in rows),'erroneous parity passes')
    return rows


def exact(w,l):
    n=w+l
    return min(1.,2*sum(math.comb(n,k) for k in range(min(w,l)+1))/2**n)


def compare(x,y,ix):
    # Outcomes in x are compared against y on exactly matched blocks.
    assert [u['digest'] for u in x]==[u['digest'] for u in y]
    w=sum(a['fail']<b['fail'] for a,b in zip(x,y))
    l=sum(a['fail']>b['fail'] for a,b in zip(x,y))
    t,s=[np.array([d['seconds'] for d in u]) for u in (x,y)]
    samples=t[ix].sum(1)/s[ix].sum(1)
    lo,hi=np.quantile(samples,[.025,.975])
    return dict(rescued=w,lost=l,delta_bler=(l-w)/len(x),paired_p=exact(w,l),
                seconds_ratio=t.sum()/s.sum(),ratio_lo=lo,ratio_hi=hi,
                faster_blocks=int((t<s).sum()))


def summarize(phases):
    digs=set()
    summary=[]
    pairs=[]
    slots=[]
    for phase in phases:
        rows=unpack(phase,digs)
        cells,grid=design(phase)
        for r,a,start,n in cells:
            ix=np.random.default_rng([10294,r,a,start]).integers(n,size=(10000,n))
            for m in METHODS:
                identity=dict(phase=phase,r=r,alpha=a/100,method=m,n=n)
                groups={}
                for b in grid:
                    g=[d for d in rows if d['r']==r and d['alpha']==a/100 and d['method']==m and d['beta']==b/1000]
                    assert len(g)==n
                    assert [d['block'] for d in g]==list(range(start,start+n))
                    counts=Counter((d['slot']-1)//2 for d in g)
                    v=[counts[t] for t in range(len(grid))]
                    assert max(v)-min(v)<=1
                    slots.append(dict(**identity,beta=b/1000,method_first=sum(d['slot']%2 for d in g),
                                      **{'position_'+str(j+1):z for j,z in enumerate(v)}))
                    groups[b]=g
                for b,g in groups.items():
                    k=sum(d['fail'] for d in g)
                    low,high=interval(k,n)
                    t=[d['seconds'] for d in g]
                    d=dict(**identity,beta=b/1000,failures=k,bler=k/n,bler_lo=low,bler_hi=high,
                           total_s=math.fsum(t),mean_s=math.fsum(t)/n,median_s=float(np.median(t)),
                           undetected=sum(x['undetected'] for x in g))
                    for name in ('first_s','retry_s','prep_s','app_s','feedback_s','ldpc_s'):
                        d[name]=math.fsum(x[name] for x in g)
                    for name in ('rounds','iterations','first_inner_errors','first_decoded_errors',
                                 'first_candidates','first_excluded','first_nll'):
                        d['mean_'+name]=math.fsum(x[name] for x in g)/n
                    if 500 in groups:
                        d.update({k+'_vs_050':v for k,v in compare(g,groups[500],ix).items()})
                    summary.append(d)
                for b,c in combinations(grid,2):
                    pairs.append(dict(**identity,reference=b/1000,alternative=c/1000,
                                      **compare(groups[c],groups[b],ix)))
    write('summary.csv',summary)
    write('pairs.csv',pairs)
    write('order.csv',slots)
    print('Unique input hashes',len(digs),'decoder seconds',round(math.fsum(d['total_s'] for d in summary),2))
    for d in summary:
        if d['phase']=='main':
            print(d['method'],d['beta'],d['failures'],*(round(d[k],3) for k in
                  ('total_s','mean_rounds','mean_iterations','seconds_ratio_vs_050','ratio_lo_vs_050','ratio_hi_vs_050')))


if __name__=='__main__':summarize(sys.argv[1:] or ['main','depths'])
