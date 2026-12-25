"""Combine verified outcomes, keeping all historical runtimes separate."""
import csv
import json
import math
from statistics import mean
from estimator_pilot.analyze import bounds
from .run import ROOT, RAW, CELLS, METHODS, COUNT, path, validate, protocol, old, CONTROL
from .checks import write, LOW


def summary(rs,r,a,m):
    n=len(rs)
    k=sum(int(u['failed']) for u in rs)
    lo,hi=bounds(k,n) if a!='all' else ('','')
    out=dict(r=r,alpha=a,method=m,blocks=n,failures=k,bler=k/n,lower95=lo,upper95=hi)
    for col in ('before','errors','logloss_bits','mean_maxprob','fixed','lost','iterations'):
        out['mean_'+col]=mean(float(u[col]) for u in rs)
    for col in ('estimate_s','ldpc_s','total_s'):
        out[col]=math.fsum(float(u[col]) for u in rs)
    out['mean_s']=out['total_s']/n
    out['undetected']=sum(int(u['parity'])*int(u['failed']) for u in rs)
    return out


def analyze():
    assert json.loads((ROOT/'protocol.json').read_text())==protocol()
    assert len(list(RAW.glob('*.json')))==COUNT*len(CELLS)
    hist={}
    with (ROOT.parent/'fig14_all/blocks.csv').open() as f:
        for row in csv.DictReader(f):
            if row['method']!='AGP':continue
            key=(int(row['r']), round(float(row['alpha'])*100), int(row['index']))
            assert key not in hist
            hist[key]=row
    seen=set()
    blocks=[]
    prior=[]
    for r,a in CELLS:
        for i in range(COUNT):
            key=(r,a,i)
            data=json.loads(path(key).read_text())
            validate(key,data)
            assert data['observations'] not in seen
            seen.add(data['observations'])
            for m,v in data['methods'].items():
                blocks.append(dict(r=r,alpha=a/100,index=i,method=m,digest=data['observations'],
                                   failed=int(v['errors']>0),**v))
            control=data['methods'][CONTROL]
            agp=hist[key]
            assert (control['errors'],control['iterations'])==(
                int(agp['first_errors']),int(agp['first_iterations']))
            paths=json.loads(old.path(key).read_text())['paths']
            prior.append(dict(r=r,alpha=a/100,index=i,method='AGP',source='fig14_all',
                              failed=int(agp['failed']),total_s=float(agp['seconds'])))
            for method,steps in paths.items():
                prior.append(dict(r=r,alpha=a/100,index=i,method='D-AGP '+method,source='direct_gls',
                                  failed=int(steps[-1]['errors']!=0),
                                  total_s=math.fsum(u['seconds'] for u in steps)))
    write('blocks.csv',blocks)
    write('previous_blocks.csv',prior)
    out=[]
    history=[]
    for r,a in [(r,a/100) for r,a in CELLS]+[('both','all')]:
        def select(rows,m):
            return [b for b in rows if b['method']==m and (a=='all' or (b['r'],b['alpha'])==(r,a))]
        for m in METHODS:
            res=summary(select(blocks,m),r,a,m)
            out.append(res)
            print(r,a,m,res['failures'],*[round(res[z],3) for z in
                  ['mean_before','mean_errors','mean_logloss_bits','total_s']])
        for m in dict.fromkeys(row['method'] for row in prior):
            rs=select(prior,m)
            k=sum(b['failed'] for b in rs)
            history.append(dict(r=r,alpha=a,method=m,source=rs[0]['source'],blocks=len(rs),
                            failures=k,bler=k/len(rs),archived_s=math.fsum(b['total_s'] for b in rs)))
    write('summary.csv',out)
    write('previous.csv',history)
    with (ROOT/'low_blocks.csv').open() as f: low=list(csv.DictReader(f))
    assert len(low)==len(LOW)*COUNT
    out=[]
    for r,a in LOW:
        rs=[x for x in low if int(x['r'])==r and float(x['alpha'])==a/100]
        assert sorted(int(x['index']) for x in rs)==list(range(COUNT))
        out.append(summary(rs,r,a/100,'Ridge'))
    write('low_summary.csv',out)


if __name__=='__main__':analyze()
