"""Validate every matched block, then compute descriptive and paired results."""
import csv
import json
import math
from collections import Counter
from functools import lru_cache
from statistics import mean

from . import ROOT, METHODS
from . import run as primary, depth_check as depth
from .depth_rule import adaptive_cut
from fig14_all import PAPER, TRIALS
from posterior_suite.analyze import interval
from posterior_waterfall.analyze import mcnemar
import numpy as np

DEPTHS=(50,*depth.DEPTHS)
SHARED=('D-APP','Q97','Linear','Q99.9','Adaptive')
SCALES={50:PAPER[50],**depth.SCALES}
BOOT=5000


def write(name,rows):
    dest=ROOT/name
    tmp=dest.with_suffix('.tmp')
    with tmp.open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(dest)


def measured(r,m):
    if r==100 and m in ('Adaptive','Linear'):return 'Q97'
    if r==50 and m=='Adaptive':return 'Q99.9'
    return m


def arms(r):
    return METHODS if r==50 else depth.methods(r)


def trial_order(r,a,i):
    methods=arms(r)
    if r==50:
        shift=i+PAPER[50].index(a)
        offsets=primary.OFFSETS
    else:
        shift=i+SCALES[r].index(a)
        offsets=[0,1,-1] if r==100 else [0,1,-1,2,-2]
        if (i//len(methods))%2: offsets.reverse()
    return [methods[(shift+k)%len(methods)] for k in offsets]


def flatten(d,m):
    h=d['paths'][m]
    first,last=h[0],h[-1]
    row=dict(r=d['r'],alpha=f"{d['a100']/100:.2f}",index=d['index'],method=m,
             order=d['order'].index(m)+1,failed=int(last['errors']>0),errors=last['errors'],
             undetected=int(last['ok'] and last['errors']>0),rounds=len(h),
             ldpc_iterations=sum(u['it'] for u in h),seconds=sum(u['seconds'] for u in h),
             first_s=first['seconds'],retry_s=sum(u['seconds'] for u in h[1:]),
             **{k+'_s':sum(u[k] for u in h) for k in ('prep','app','ldpc','feedback')},
             first_excluded=first['excluded'],first_candidates_per_symbol=first['candidates']/2048,
             first_inner_errors=first['inner_errors'],first_ldpc_errors=first['errors'],
             first_nll=first['nll'],last_excluded=last['excluded'],last_excluded_errors=last['both'])
    # The additional overhead includes the online checks and Python call boundaries.
    assert row['seconds']>=sum(row[k+'_s'] for k in ('prep','app','ldpc','feedback'))
    return row


def read_all():
    if not __debug__:raise RuntimeError('Enable validation')
    data={}
    for raw,sig,depths in [(primary.RAW,primary.protocol(),(50,)),(depth.DATA,depth.signature(),depth.DEPTHS)]:
        assert sig==json.loads((raw/'protocol.json').read_text())
        assert len(list(raw.glob('*-*-*.json')))==sum(TRIALS*len(SCALES[r]) for r in depths)
        for r in depths:
            positions=Counter()
            for a in SCALES[r]:
                opts=primary.thresholds(r,a)
                adaptive=adaptive_cut(r,a)
                opts={**opts,'Adaptive':(adaptive,adaptive)}
                expected={m:list(opts[m]) for m in arms(r)}
                for m in SHARED: assert tuple(expected[measured(r,m)])==opts[m]
                for i in range(TRIALS):
                    key=r,a,i
                    d=json.loads(primary.path(key,raw).read_text())
                    (primary.validate if r==50 else depth.check)(key,d)
                    assert d['cuts']==expected and d['order']==trial_order(*key)
                    positions.update(enumerate(d['order']))
                    for m,h in d['paths'].items():
                        if m in ('D-APP','Q97'):
                            old=depth.original()[r,a,i,'D-AGP' if m=='Q97' else m]
                            assert old==[len(h),sum(u['it'] for u in h),h[-1]['errors'],h[-1]['ok'],
                                         h[0]['errors'],h[0]['it']],(key,m)
                        assert all(math.isfinite(v) for u in h for v in u.values())
                        if m=='D-APP':assert h[0]['candidates']==2048*256 and h[0]['excluded']==0
                    data[key]=d
            assert len(positions)==len(arms(r))**2
            if r==50:assert set(positions.values())=={100}
    assert len(data)==1700
    return data


def brief(rows):
    n=len(rows)
    k=sum(b['failed'] for b in rows)
    seconds=sum(b['seconds'] for b in rows)
    lo,hi=interval(n,k) if n==TRIALS else ('','')
    return dict(blocks=n,failures=k,bler=k/n,bler_low95=lo,bler_high95=hi,
                total_s=seconds,mean_s=seconds/n,undetected=sum(b['undetected'] for b in rows),
                blocks_retried=sum(b['rounds']>1 for b in rows),
                mean_rounds=mean(b['rounds'] for b in rows),
                mean_ldpc_iterations=mean(b['ldpc_iterations'] for b in rows),
                **{'total_'+k:sum(b[k] for b in rows) for k in ('first_s','retry_s','prep_s','app_s','ldpc_s','feedback_s')},
                **{'mean_'+k:mean(b[k] for b in rows) for k in ('first_excluded','first_candidates_per_symbol',
                    'first_inner_errors','first_ldpc_errors','first_nll')})


@lru_cache(maxsize=1)
def draws(r,a):
    # Share bootstrap draws across all methods, including the pooled comparisons.
    rng=np.random.default_rng([49106,r,a])
    return rng.multinomial(TRIALS,[1/TRIALS]*TRIALS,size=BOOT).astype(float)


def paired(key,base,m,x,y,tx,ty):
    b=np.array([u['failed'] for u in x])
    w=np.array([u['failed'] for u in y])
    gain=int((b>w).sum())
    loss=int((b<w).sum())
    assert gain-loss==b.sum()-w.sum()
    lo,hi=np.quantile(ty/tx,[.025,.975])
    return dict(**key,baseline=base,method=m,blocks=len(x),baseline_failed=int(b.sum()),
                method_failed=int(w.sum()),rescued=gain,lost=loss,both_failed=int((w*b).sum()),
                delta_bler=(w-b).mean(),exact_mcnemar_p=mcnemar(gain,loss),
                time_ratio=sum(u['seconds'] for u in y)/sum(u['seconds'] for u in x),
                ratio_low95=lo,ratio_high95=hi)


def round_stats(key,m,histories):
    out=[]
    for j in range(max(map(len,histories))):
        us=[h[j] for h in histories if len(h)>j]
        errors=sum(u['errors'] for u in us)
        both=sum(u['both'] for u in us)
        reentry=sum(u['reentered'] for u in us) if j else 0
        prev=sum(h[j-1]['excluded'] for h in histories if len(h)>j) if j else 0
        out.append(dict(**key,method=m,round=j+1,active=len(us),parity_passes=sum(u['ok'] for u in us),
                   total_s=sum(u['seconds'] for u in us),mean_candidates=mean(u['candidates']/2048 for u in us),
                   mean_excluded=mean(u['excluded'] for u in us),mean_inner_errors=mean(u['inner_errors'] for u in us),
                   mean_nll=mean(u['nll'] for u in us),mean_post_ldpc_errors=errors/len(us),
                   errors_also_excluded=both,share_errors_also_excluded=both/errors if errors else '',
                   previous_exclusions=prev,reentered=reentry,reentry_fraction=reentry/prev if prev else '',
                   newly_excluded=sum(u['dropped'] for u in us) if j else ''))
    return out


def analyze(data):
    blocks={(*k,m):flatten(d,m) for k,d in data.items() for m in arms(k[0])}
    assert len(blocks)==10300
    summary,comparison,transfer,rounds,cuts=[],[],[],[],[]
    for r,aa in SCALES.items():
        # One set of bootstrap column sums per scale. Never pair inputs across depths.
        boot={}
        for a in aa:
            matrix=np.array([[blocks[r,a,i,m]['seconds'] for m in arms(r)] for i in range(TRIALS)])
            boot[a]=draws(r,a)@matrix
        groups=[(f'{a/100:.2f}',(a,),arms(r)) for a in aa]
        if r==50:
            groups.extend([('all',aa,METHODS),('0.60-0.85',aa[:-2],METHODS),
                           ('0.90-0.95',aa[-2:],METHODS)])
        groups.append(('common',depth.ALPHAS,SHARED))
        for name,scales,methods in groups:
            key=dict(r=r,alpha=name)
            cohort=[(r,a,i) for a in scales for i in range(TRIALS)]
            times=sum(boot[a] for a in scales)
            rows,bt={},{}
            for m in methods:
                arm=measured(r,m)
                rows[m]=[blocks[*k,arm] for k in cohort]
                bt[m]=times[:,arms(r).index(arm)]
                bs=brief(rows[m])
                desc=dict(**key,method=m,measured_as=arm,**bs)
                if name=='common':
                    transfer.append(desc)
                else:
                    summary.append(desc)
                    if name=='all' or len(scales)==1:
                        rounds.extend(round_stats(key,m,[data[k]['paths'][m] for k in cohort]))
                    if len(scales)==1:
                        c,t=data[cohort[0]]['cuts'][m]
                        cuts.append(dict(**key,method=m,first_nll_cut=c,retry_nll_cut=t,
                            first_min_weight=math.exp(-c) if c is not None else '',
                            retry_min_weight=math.exp(-t) if t is not None else '',
                            empirical_first_omission=bs['mean_first_excluded']/2048,
                            mean_first_candidates=bs['mean_first_candidates_per_symbol']))
            pairs=[(ref,m) for ref in ('D-APP','Q97') for m in methods if m!=ref and (ref,m)!=('Q97','D-APP')]
            if 'First99.9' in methods:
                pairs.extend([(m,'Q99.9') for m in ('First99.9','Retry99.9')])
            for ref,m in pairs:
                comparison.append(paired(key,ref,m,rows[ref],rows[m],bt[ref],bt[m]))
    for name,rows in [('blocks.csv',list(blocks.values())),('summary.csv',summary),
                      ('paired.csv',comparison),('transfer.csv',transfer),('rounds.csv',rounds),('cuts.csv',cuts)]:
        write(name,rows)
        print(name,len(rows))
    for b in summary:
        if b['alpha']=='all':
            print(b['method'],b['failures'],round(b['total_s'],2),b['blocks_retried'],round(b['mean_rounds'],2))


if __name__=='__main__':analyze(read_all())
