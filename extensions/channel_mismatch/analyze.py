"""Analyze matched block pairs and retain all online decoder costs."""
from collections import Counter
import csv
import json
import math
import numpy as np
from .run import ROOT,RAW,CELLS,METHODS,PROFILES,COUNT,path,signature,validate


def write(name,rows):
    cols=list(dict.fromkeys(k for row in rows for k in row))
    with (ROOT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def interval(k,n):
    # Invert the binomial cumulative probabilities for pointwise exact intervals.
    def quantile(j,target):
        lo,hi=0.,1.
        for _ in range(60):
            u=(lo+hi)/2
            cdf=math.fsum(math.comb(n,i)*u**i*(1-u)**(n-i) for i in range(j+1))
            if cdf>target:lo=u
            else:hi=u
        return (lo+hi)/2
    return 0. if k==0 else quantile(k-1,.975),1. if k==n else quantile(k,.025)


def extract():
    sig=json.loads((ROOT/'protocol.json').read_text())
    assert sig==signature()
    assert len(list(RAW.glob('*.json')))==len(CELLS)*COUNT
    modelrows=[]
    for model in sig['models']:
        sub=model.pop('p_sub')
        for j,source in enumerate('ACGT'):
            for i,output in enumerate('ACGT'):
                model[f'{source}_to_{output}']=sub[i][j]
        modelrows.append(model)
    write('assumptions.csv',modelrows)
    ids=set()
    block={}
    rounds=[]
    orders=Counter()
    method_orders=Counter()
    for r,a in CELLS:
        for i in range(COUNT):
            key=(r,a,i)
            data=json.loads(path(key).read_text())
            validate(key,data)
            assert data['digest'] not in ids
            ids.add(data['digest'])
            for j,(p,arms) in enumerate(data['profiles'].items(),1):
                orders[r,p,j]+=1
                for k,(m,h) in enumerate(arms.items(),1):
                    method_orders[r,p,m,k]+=1
                    ident=dict(reads=r,alpha=a/100,index=i,profile=p,method=m)
                    for step,u in enumerate(h,1):
                        rounds.append(dict(**ident,step=step,**u))
                    z=h[-1]
                    total=math.fsum(u['seconds'] for u in h)
                    block[r,a,i,p,m]=dict(**ident,profile_order=j,method_order=k,
                        digest=data['digest'],failed=int(z['errors']>0),
                        undetected=int(z['ok'] and z['errors']>0),errors=z['errors'],
                        rounds=len(h),iterations=sum(u['it'] for u in h),total_s=total,
                        first_s=h[0]['seconds'],retry_s=total-h[0]['seconds'],
                        app_s=math.fsum(u['app'] for u in h),ldpc_s=math.fsum(u['ldpc'] for u in h),
                        initial_errors=h[0]['errors'],initial_nll=h[0]['nll'],
                        initial_candidates=h[0]['candidates']/2048,
                        initial_miss_rate=h[0]['excluded']/2048)
    assert set(orders.values())=={COUNT//5} and len(orders)==2*5*5
    assert set(method_orders.values())=={COUNT//2} and len(method_orders)==2*5*2*2
    write('blocks.csv',list(block.values()))
    write('rounds.csv',rounds)
    print('Inputs, decodes, rounds, undetected failures:',len(ids),len(block),len(rounds),
          sum(x['undetected'] for x in block.values()))
    return block


def compare(current,base,picks):
    gain=sum(x['failed']<y['failed'] for x,y in zip(current,base,strict=True))
    lost=sum(x['failed']>y['failed'] for x,y in zip(current,base,strict=True))
    discordant=gain+lost
    p=min(1.,2*sum(math.comb(discordant,j) for j in range(min(gain,lost)+1))/2**discordant)
    t,u=[np.array([x['total_s'] for x in rows]) for rows in [current,base]]
    lo,hi=np.quantile(t[picks].sum(1)/u[picks].sum(1),[.025,.975])
    return dict(gained=gain,lost=lost,delta_bler=(lost-gain)/len(current),paired_p=p,
                time_ratio=t.sum()/u.sum(),time_lower95=lo,time_upper95=hi)


def analyze():
    blocks=extract()
    summary=[]
    paired=[]
    rng=np.random.default_rng(240994)
    for r,a,cells in [(r,a/100,[(r,a)]) for r,a in CELLS]+[('both','pooled',CELLS)]:
        pick=np.hstack([j*COUNT+rng.integers(COUNT,size=(10000,COUNT)) for j in range(len(cells))])
        def group(p,m):
            return [blocks[dep,alpha,i,p,m] for dep,alpha in cells for i in range(COUNT)]
        for profile in PROFILES:
            for method in METHODS:
                rows=group(profile,method)
                n=len(rows)
                k=sum(x['failed'] for x in rows)
                lo,hi=interval(k,n) if len(cells)==1 else ('','')
                out=dict(reads=r,alpha=a,profile=profile,method=method,blocks=n,failures=k,
                         bler=k/n,lower95=lo,upper95=hi,undetected=sum(x['undetected'] for x in rows))
                for col in ('total_s','first_s','retry_s','app_s','ldpc_s'):
                    out[col]=math.fsum(x[col] for x in rows)
                for col in ('total_s','rounds','iterations','initial_errors','initial_nll',
                            'initial_candidates','initial_miss_rate'):
                    out['mean_'+col]=math.fsum(x[col] for x in rows)/n
                out.update(compare(rows,group('matched',method),pick))
                summary.append(out)
                print(r,profile,method,k,n,round(out['total_s'],2),out['lost'],out['gained'])
            paired.append(dict(reads=r,alpha=a,profile=profile,method='D-AGP',baseline='D-APP',blocks=n,
                         **compare(group(profile,'D-AGP'),group(profile,'D-APP'),pick)))
    write('summary.csv',summary)
    write('paired_methods.csv',paired)


if __name__=='__main__':analyze()
