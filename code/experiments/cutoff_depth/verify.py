"""Cross-check the tables and replay the selected decoder without transmitting labels."""
import csv
import json
from math import isclose,fsum
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from . import ROOT,screen as sc,validate as v,policy
from .analyze import baseline_data


def rows(filename):
    with (ROOT/filename).open() as f:return list(csv.DictReader(f))


def tables(data):
    # Match each physical call to its full saved trajectory, then build groups from the CSV.
    blocks=rows('blocks.csv')
    assert len(blocks)==sum(len(d['paths']) for d in data.values())
    by_key={}
    for b in blocks:
        r,a,i=int(b['r']),round(100*float(b['alpha'])),int(b['index'])
        k=r,a,i
        p=b['policy']
        assert (k,p) not in by_key
        h=data[k]['paths'][p]
        assert int(b['wrong_symbols'])==h[-1]['errors']
        assert int(b['failed'])==int(h[-1]['errors']>0)
        assert int(b['rounds'])==len(h)
        assert int(b['iterations'])==sum(u['it'] for u in h)
        assert isclose(float(b['seconds']),fsum(u['seconds'] for u in h))
        assert isclose(float(b['seconds']),float(b['first_s'])+float(b['retry_s']))
        by_key[k,p]=b
    reports={}
    for row in rows('summary.csv'):
        depth,group,alpha,method=[row[k] for k in ('r','group','alpha','method')]
        results={}
        for key in data:
            r,a,i=key
            if depth!='all' and r!=int(depth):continue
            if alpha and a!=round(float(alpha)*100):continue
            if group=='peak' and a!=max(sc.PAPER[r]):continue
            if group=='balanced' and i>=120:continue
            label=v.keyname(v.arms(r)[method])
            results[key]=by_key[key,label]
        assert len(results)==int(row['blocks'])
        errors={k for k,b in results.items() if int(b['failed'])}
        seconds=fsum(float(b['seconds']) for b in results.values())
        assert len(errors)==int(row['failures']) and isclose(len(errors)/len(results),float(row['bler']))
        assert isclose(seconds,float(row['total_seconds']))
        reports[depth,group,alpha,method]=errors,seconds
    for row in rows('paired.csv'):
        key=row['r'],row['group'],row['alpha']
        f1,t1=reports[*key,row['baseline']]
        f2,t2=reports[*key,row['method']]
        assert (len(f1-f2),len(f2-f1),len(f1&f2))==tuple(int(row[m]) for m in ('rescued','lost','both_failed'))
        assert isclose(t2/t1,float(row['time_ratio']))
    print(f'Checked {len(blocks)} distinct method runs on {len(data)} new blocks, all summary totals and all paired outcomes.',flush=True)


def replay(key):
    r,a,i=key
    code,_,x,reads=sc.sample(*key)
    record=json.loads(sc.path(v.DATA,key).read_text())
    failed=[]
    for strategy,m in [('selected','Selected'),('retry','Retry99.9')]:
        guess,ok,it=policy.decode(code,reads,a,strategy=strategy)
        errors=int((guess!=x).sum())
        h=record['paths'][v.keyname(v.arms(r)[m])]
        assert (errors,int(ok),it)==(h[-1]['errors'],h[-1]['ok'],[u['it'] for u in h]),key
        failed.append(int(errors>0))
    return failed


def verify():
    if not __debug__:raise RuntimeError('Enable validation')
    data=baseline_data()
    tables(data)
    audit=set()
    for key,d in data.items():
        r,a,i=key
        if i==v.START or any(h[-1]['errors'] for h in d['paths'].values()):audit.add(key)
    with ProcessPoolExecutor(max_workers=sc.WORKERS,mp_context=get_context('spawn'),initializer=policy.install) as pool:
        failed=[sum(f) for f in zip(*pool.map(replay,sorted(audit)))]
    print(f'Checked the opt-in decoder on {len(audit)} inputs, covering each of the {len(sc.GRID)} conditions and every block failed by any method.')
    print(f'Outcomes and iteration counts matched in both replays. Failures for selected = {failed[0]}, retry = {failed[1]}.')
    policy.install()
    code,_,x,w=sc.sample(50,95,0)
    y,ok,it=policy.decode(code,w,95,strategy='retry')
    old=json.loads(sc.base.path((50,95,0)).read_text())['paths']['Retry99.9']
    assert ok and (x==y).all() and it==[u['it'] for u in old]
    print('The 50-read retry option also matched the earlier replay at alpha 0.95, index 0.')


if __name__=='__main__':verify()
