"""Matched decoder and soft-input diagnostics for all completed blocks."""
import csv
import json
import math
from statistics import mean
from estimator_pilot.analyze import bounds
from .run import (ROOT, RAW, MAIN, LOW, METHODS, COUNT, ROUNDS, path, protocol,
                  reference, validate)


def write(name, data):
    assert data
    with (ROOT/name).open('w',newline='') as f:
        wr = csv.DictWriter(f, fieldnames=data[0].keys())
        wr.writeheader()
        wr.writerows(data)


def load():
    assert json.loads((ROOT/'protocol.json').read_text())==protocol()
    assert len(list(RAW.glob('*.json')))==(len(MAIN)+len(LOW))*COUNT
    seen=set()
    blocks=[]
    rounds=[]
    for r,a in MAIN+LOW:
        cohort='main' if (r,a) in MAIN else 'low'
        for i in range(COUNT):
            key=(r,a,i)
            row=json.loads(path(key).read_text())
            validate(key,row)
            assert row['digest'] not in seen
            seen.add(row['digest'])
            for method,steps in row['methods'].items():
                info=dict(cohort=cohort, r=r, alpha=a/100, index=i, method=method)
                first,last=steps[0],steps[-1]
                for u in steps:
                    rounds.append(dict(**info,**u))
                blocks.append(dict(**info,digest=row['digest'],rounds=len(steps),
                    iterations=sum(u['iterations'] for u in steps),
                    first_failed=int(first['errors']>0),failed=int(last['errors']>0),
                    rescued=int(first['errors']>0 and last['errors']==0),
                    undetected=int(last['parity'] and last['errors']>0),
                    first_errors=first['errors'],errors=last['errors'],
                    first_confidence=first['mean_maxprob'],confidence=last['mean_maxprob'],
                    first_accuracy=1-first['before']/2048,accuracy=1-last['before']/2048,
                    first_loss=first['logloss_bits'],loss=last['logloss_bits'],
                    first_s=first['total_s'],archived_s=float(reference()[*key,method]['total_s']),
                    estimation_s=first['prep_s'],feedback_s=math.fsum(u['prep_s'] for u in steps[1:]),
                    ldpc_s=math.fsum(u['ldpc_s'] for u in steps),
                    total_s=math.fsum(u['total_s'] for u in steps)))
    write('blocks.csv',blocks)
    write('rounds.csv',rounds)
    return blocks,rounds


def summarize(rows, cohort, r, a, method):
    n=len(rows)
    def total(k):return sum(x[k] for x in rows)
    k=total('failed')
    lo,hi=bounds(k,n) if a!='all' else ('','')
    assert k+total('rescued')==total('first_failed')
    result=dict(cohort=cohort,r=r,alpha=a,method=method,blocks=n,
                first_failures=total('first_failed'),failures=k,rescued=total('rescued'),
                first_bler=total('first_failed')/n,bler=k/n,lower95=lo,upper95=hi,
                undetected=total('undetected'))
    for col in ('rounds','iterations','first_errors','errors','first_confidence','confidence',
                'first_accuracy','accuracy','first_loss','loss'):
        result['mean_'+col]=mean(b[col] for b in rows)
    for col in ('first_s','archived_s','estimation_s','feedback_s','ldpc_s','total_s'):
        result[col]=math.fsum(b[col] for b in rows)
    result['mean_s']=result['total_s']/n
    assert abs(result['total_s']-sum(result[c] for c in ('estimation_s','feedback_s','ldpc_s')))<1e-6
    return result


def analyze():
    blocks,rounds=load()
    summary=[]
    traces=[]
    for cohort,cells,methods in [('main',MAIN,METHODS),('low',LOW,('Ridge',))]:
        points=[(r,a/100) for r,a in cells]
        if cohort=='main':points.append(('both','all'))
        for r,a in points:
            for m in methods:
                def match(b):
                    return b['method']==m and b['cohort']==cohort and (
                        a=='all' or (b['r']==r and b['alpha']==a))
                data=[b for b in blocks if match(b)]
                assert len(data)==COUNT*(len(cells) if a=='all' else 1)
                row=summarize(data,cohort,r,a,m)
                summary.append(row)
                print(r,a,m,row['first_failures'],'->',row['failures'],
                      round(row['first_s'],3),round(row['total_s'],3))
                rr=[b for b in rounds if match(b)]
                for step in range(1,ROUNDS+1):
                    active=[u for u in rr if u['step']==step]
                    if not active:break
                    traces.append(dict(cohort=cohort,r=r,alpha=a,method=m,step=step,
                        active=len(active),solved=sum(u['errors']==0 for u in active),
                        input_confidence=mean(u['mean_maxprob'] for u in active),
                        input_accuracy=1-mean(u['before'] for u in active)/2048,
                        input_loss_bits=mean(u['logloss_bits'] for u in active),
                        mean_errors=mean(u['errors'] for u in active)))
    write('summary.csv',summary)
    write('trace.csv',traces)
    print(len(blocks),'decodes and',len(rounds),'rounds. Undetected errors:',sum(b['undetected'] for b in blocks))


if __name__=='__main__':analyze()
