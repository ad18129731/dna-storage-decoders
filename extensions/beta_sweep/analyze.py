"""Compare beta values on matched blocks, separating screening from holdout."""
import csv
import json
import math
from collections import Counter,defaultdict
from statistics import mean
import numpy as np
from .models import ROOT,CELLS,BETAS,BASE,METHODS,SCREEN_N,CONFIRM_N,value
from .run import protocol,path,validate,keys,selected,CAL
from channel_mismatch.analyze import interval
from . import stress,repeat


def write(name,rows):
    with (ROOT/name).open('w',newline='') as f:
        fields=list(dict.fromkeys(k for d in rows for k in d))
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def unpack(phases):
    blocks=[]
    rounds=[]
    digests=set()
    for phase in phases:
        extra={'stress':stress,'repeat':repeat}.get(phase)
        sig=extra.signature() if extra else protocol(phase)
        assert json.loads((ROOT/f'{phase}_protocol.json').read_text())==sig
        tasks=[(phase,stress.DEPTH,stress.SCALE,i) for i in range(extra.N)] if extra else keys(phase)
        assert len(list((ROOT/phase).glob('*.json')))==len(tasks)
        slots=Counter()
        for key in tasks:
            _,r,a,i=key
            d=json.loads((extra.path(i) if extra else path(key)).read_text())
            if extra:extra.validate(i,d)
            else:validate(key,d)
            assert d['digest'] not in digests
            digests.add(d['digest'])
            for pos,t in enumerate(d['results']):
                b,m,h=t['beta'],t['method'],t['rounds']
                if phase=='sweep':slots[r,a,b,m,pos]+=1
                identity=dict(phase=phase,r=r,alpha=a/100,index=d['index'],method=m,
                              label=b,beta=value(b))
                for step,u in enumerate(h,1):
                    rounds.append(dict(**identity,step=step,**u))
                first,last=h[0],h[-1]
                total=math.fsum(x['seconds'] for x in h)
                assert all(x['seconds']+1e-8>=x['prep']+x['app']+x['feedback']+x['ldpc'] for x in h)
                blocks.append(dict(**identity,slot=pos+1,digest=d['digest'],errors=last['errors'],
                    failed=int(last['errors']>0),undetected=int(last['errors']>0 and last['ok']),
                    rounds=len(h),iterations=sum(x['it'] for x in h),total_s=total,
                    first_s=first['seconds'],retry_s=total-first['seconds'],
                    first_errors=first['errors'],first_nll=first['nll'],
                    first_k=first['candidates']/2048,first_miss=first['excluded']/2048,
                    **{k+'_s':math.fsum(x[k] for x in h) for k in ('prep','app','feedback','ldpc')}))
        if phase=='sweep':
            for r,a in CELLS:
                for b in BETAS:
                    for m in METHODS:
                        assert sum(slots[r,a,b,m,k] for k in range(0,16,2))==4
                        for j in range(8):
                            assert slots[r,a,b,m,2*j]+slots[r,a,b,m,2*j+1]==1
    write('blocks.csv',blocks)
    write('rounds.csv',rounds)
    models=json.loads(CAL.read_text())
    if 'stress' in phases: models+=json.loads(stress.CAL.read_text())
    write('models.csv',models)
    print(len(digests),'distinct input blocks,',len(blocks),'decodes,',len(rounds),'rounds,',
          sum(b['undetected'] for b in blocks),'wrong blocks passing parity')
    return blocks


def compare(rows,base,draws):
    assert [v['digest'] for v in rows]==[v['digest'] for v in base]
    win=sum(x['failed']<y['failed'] for x,y in zip(rows,base))
    loss=sum(x['failed']>y['failed'] for x,y in zip(rows,base))
    discordant=win+loss
    p=min(1.,2*sum(math.comb(discordant,k) for k in range(1+min(win,loss)))/2**discordant)
    x,y=[np.array([v['total_s'] for v in z]) for z in (rows,base)]
    ratio=x[draws].sum(axis=1)/y[draws].sum(axis=1)
    lo,hi=np.quantile(ratio,(.025,.975))
    return dict(rescued=win,lost=loss,delta_bler=(loss-win)/len(rows),
                exact_p=p,time_ratio=x.sum()/y.sum(),time_lo=lo,time_hi=hi,
                faster_blocks=int(sum(x<y)))


def summarize(blocks,phases):
    groups=defaultdict(list)
    for row in blocks:
        k=(row['phase'],row['r'],row['method'],row['label'])
        groups[k].append(row)
    out=[]
    rng=np.random.default_rng(291230)
    for phase in phases:
        extra={'stress':stress,'repeat':repeat}.get(phase)
        n={'sweep':SCREEN_N,'confirm':CONFIRM_N,'stress':stress.N,'repeat':repeat.N}[phase]
        for r in ((stress.DEPTH,) if extra else (50,100)):
            scales=[stress.SCALE/100] if extra else [a/100 for depth,a in CELLS if depth==r]
            for a in (scales if extra else scales+['all']):
                count=len(scales) if a=='all' else 1
                draws=np.hstack([j*n+rng.integers(n,size=(10000,n)) for j in range(count)])
                for m in METHODS:
                    def sample(b):
                        data=groups.get((phase,r,m,b),[])
                        return sorted([z for z in data if a=='all' or z['alpha']==a],
                                      key=lambda z:(z['alpha'],z['index']))
                    base=sample(BASE)
                    assert len(base)==n*count
                    for b in BETAS:
                        rows=sample(b)
                        if not rows:continue
                        assert len(rows)==n*count
                        failures=sum(z['failed'] for z in rows)
                        lo,hi=interval(failures,len(rows)) if count==1 else ('','')
                        d=dict(phase=phase,r=r,alpha=a,method=m,label=b,beta=value(b),
                               blocks=len(rows),failures=failures,bler=failures/len(rows),
                               lower95=lo,upper95=hi,undetected=sum(z['undetected'] for z in rows))
                        for col in ('total_s','first_s','retry_s','prep_s','app_s','feedback_s','ldpc_s'):
                            d[col]=math.fsum(z[col] for z in rows)
                        for col in ('total_s','iterations','rounds','first_nll','first_errors','first_k','first_miss'):
                            d['mean_'+col]=mean(z[col] for z in rows)
                        d.update(compare(rows,base,draws))
                        out.append(d)
    write('summary.csv',out)
    pooled=[x for x in out if x['alpha']=='all']
    write('pooled.csv',pooled)
    single=[]
    for phase in ('stress','repeat'):
        subset=[x for x in out if x['phase']==phase]
        if subset:write(phase+'.csv',subset)
        single.extend(subset)
    for row in pooled+single:
        print(row['phase'],row['r'],row['method'],row['label'],
              row['failures'],row['blocks'],*(round(row[k],3) for k in
                      ('total_s','time_ratio','time_lo','time_hi','rescued','lost')))
    if 'confirm' in phases:
        winners=[]
        for r in (50,100):
            for m in METHODS:
                choice=selected()[str(r)][m]
                grid=[z for z in pooled if z['phase']=='sweep' and z['r']==r and z['method']==m]
                for target,label in choice.items():
                    z=next(x for x in pooled if x['phase']=='confirm' and x['r']==r and
                           x['method']==m and x['label']==label)
                    base=next(x for x in pooled if x['phase']=='confirm' and x['r']==r and
                              x['method']==m and x['label']==BASE)
                    winners.append(dict(r=r,method=m,criterion=target,alternative=label,blocks=z['blocks'],
                             sweep_lowest_bler='|'.join(x['label'] for x in grid if
                                   x['failures']==min(u['failures'] for u in grid)),
                             sweep_fastest=min(grid,key=lambda x:x['total_s'])['label'],
                             failures_050=base['failures'],failures_alt=z['failures'],
                             seconds_050=base['total_s'],seconds_alt=z['total_s'],
                             **{q:z[q] for q in ('rescued','lost','exact_p','time_ratio','time_lo','time_hi')}))
        write('validation.csv',winners)


def high_noise_pairs(blocks):
    rng=np.random.default_rng(291231)
    comparisons=[]
    for phase,size in [('stress',stress.N),('repeat',repeat.N)]:
        draws=rng.integers(size,size=(10000,size))
        for m in METHODS:
            def group(label):
                sample=[x for x in blocks if x['phase']==phase and x['method']==m and x['label']==label]
                assert len(sample)==size
                return sorted(sample,key=lambda x:x['index'])
            z=compare(group('0.60'),group('0.55'),draws)
            comparisons.append(dict(phase=phase,method=m,blocks=size,reference='0.55',alternative='0.60',**z))
    write('higher_beta.csv',comparisons)


def main():
    phases=['sweep','confirm','stress','repeat']
    blocks=unpack(phases)
    summarize(blocks,phases)
    high_noise_pairs(blocks)


if __name__=='__main__':main()
