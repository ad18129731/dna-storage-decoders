"""Check scaling rules at two shared scales and the largest plotted scale per depth."""
import csv
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
from .run import (ROOT, WORKERS, TRIALS, path, now, protocol, setup_worker, decode,
                  thresholds, sample, validate, check_path, save, hashlib, json)
from .depth_rule import adaptive_cut
from fig14_all import PAPER

DEPTHS=(60,70,100)
ALPHAS=(90,95)
SCALES={r:(*ALPHAS,PAPER[r][-1]) for r in DEPTHS}
DATA=ROOT/'transfer'


def methods(r):
    if r==100: return ('D-APP','Q97','Q99.9')
    return ('D-APP','Q97','Linear','Q99.9','Adaptive')


def signature():
    sig=protocol()
    for name in ('depth_rule.py','depth_check.py'):
        sig['inputs']['pruning50/'+name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    sig.update(r=list(DEPTHS),scales={str(r):list(SCALES[r]) for r in DEPTHS},methods={str(r):list(methods(r)) for r in DEPTHS},
               stream='[481203,a,index,r] when r<100 and [481203,a,index] when r=100')
    return sig


def job(key):
    r,a,i=key
    inputs=sample(r,a,i)
    opts=thresholds(r,a)
    cut=adaptive_cut(r,a)
    opts={**opts,'Adaptive':(cut,cut)}
    arms=methods(r)
    offsets=[0,1,-1] if r==100 else [0,1,-1,2,-2]
    # Reverse every full group to balance preceding methods for odd numbers of arms.
    if (i//len(arms))%2: offsets.reverse()
    shift=i+SCALES[r].index(a)
    order=[arms[(shift+k)%len(arms)] for k in offsets]
    paths={m:decode(inputs,opts[m]) for m in order}
    return dict(r=r,a100=a,index=i,order=order,cuts={m:opts[m] for m in arms},paths=paths)


@lru_cache(None)
def original():
    cols=('rounds','iterations','errors','syndrome_zero','first_errors','first_iterations')
    with (ROOT.parent/'fig14_all/blocks.csv').open() as f:
        return {(int(row['r']),round(100*float(row['alpha'])),int(row['index']),row['method']):
                [int(row[k]) for k in cols] for row in csv.DictReader(f)
                if row['method'] in ('D-APP','D-AGP')}


def check(key,d):
    r,a,i=key
    if r<100:
        validate(key,d,methods(r))
        return
    assert key==(d['r'],d['a100'],d['index'])
    assert d['order']==list(d['paths']) and set(d['order'])==set(methods(r))
    for m,h in d['paths'].items():
        check_path(h)
        if m!='Q99.9':
            rec=original()[r,a,i,'D-APP' if m=='D-APP' else 'D-AGP']
            assert [len(h),sum(u['it'] for u in h),h[-1]['errors'],h[-1]['ok'],h[0]['errors'],h[0]['it']]==rec


def main():
    if not __debug__: raise RuntimeError('Enable verification')
    DATA.mkdir(exist_ok=True)
    f=DATA/'protocol.json'
    sig=signature()
    if f.exists():
        assert sig==json.loads(f.read_text())
    else:
        assert not list(DATA.glob('*.json'))
        save(f,sig)
    todo=[]
    for i in range(TRIALS):
        for j in range(3):
            for r in DEPTHS:
                key=r,SCALES[r][j],i
                if path(key,DATA).exists(): check(key,json.loads(path(key,DATA).read_text()))
                else:todo.append(key)
    if not todo:
        print('All 900 transfer blocks verified.')
        return
    start=now()
    with ProcessPoolExecutor(max_workers=WORKERS,mp_context=get_context('spawn'),initializer=setup_worker) as pool:
        active={pool.submit(job,k):k for k in todo}
        for n,future in enumerate(as_completed(active),1):
            d=future.result()
            key=active[future]
            check(key,d)
            save(path(key,DATA),d)
            if n==1 or not n%50 or n==len(todo):
                print(n,len(todo),round(now()-start,1),'seconds',flush=True)
    save(ROOT/('transfer-time-%d.json'%len(todo)),dict(blocks=len(todo),seconds=now()-start,workers=WORKERS))


if __name__=='__main__':main()
