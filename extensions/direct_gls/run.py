"""Retime all four estimators on the 96 matched study blocks."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from itertools import permutations
from multiprocessing import get_context
from time import perf_counter
import hashlib,json,platform
from estimator_pilot import run as previous
from estimator_pilot.models import scorer,TOL,LIMIT
from fig14_all.depth import install,config,code_for,sample,fast
from pruning50.run import decode,check_path
from posterior_suite.run import save
from .models import (np,ROOT,DIRECT,METHODS,CELLS,COUNT,compact,design,direct_scorer)

RAW=ROOT/'raw'
WORKERS=4
# For each condition, each of the 24 possible orders appears exactly once.
ORDERS=list(permutations(METHODS))
np.random.default_rng(64109).shuffle(ORDERS)


def protocol():
    old=previous.protocol()
    assert old==json.loads((previous.ROOT/'protocol.json').read_text())
    files=['models.py','run.py','normal.cpp','normal.so','build.sh',
           'calibrate.py','selection.csv']+[f'params_{r}_{a}.json' for r,a in CELLS]
    return dict(previous=old,files={x:hashlib.sha256((ROOT/x).read_bytes()).hexdigest() for x in files},
                workers=WORKERS,methods=list(METHODS),cells=list(map(list,CELLS)),blocks=COUNT,
                order_seed=64109,tuning_words=96,tuning_prefix=386591,cutoff=.97)


@lru_cache(None)
def params(r,a):
    result=json.loads((ROOT/f'params_{r}_{a}.json').read_text())
    for m in ('Ridge','GLS'):assert result[m]==previous.params(r,a)[m]
    return result


def path(key):
    return RAW/previous.path(key).name


def receiver(r,a,m,stats):
    p=params(r,a)[m]
    if m=='Ridge':fn=config(r,a)[1]
    elif m=='GLS':fn=scorer(design(r,a),m,p,stats)
    else:fn=direct_scorer(compact(r,a),m,p)
    return fn,p['cut']


def init():
    install()
    code_for(0)
    for r,a in CELLS:
        params(r,a)
        compact(r,a)
        design(r,a)
    for r,a in CELLS[::2]:
        code,cfg,x,words=sample(r,a,9999)
        for m in METHODS:
            fn,cut=receiver(r,a,m,[])
            g,*_=fast.inner(words[:1],(cfg[0],fn,{'agp':cut}),'agp')
            fast.decode(code,np.tile(g,(16,1)),1)


def fingerprint(x,words):
    h=hashlib.sha256(x.tobytes())
    for w in words:
        for y in w:
            h.update(len(y).to_bytes(2,'little'))
            h.update(y.astype('uint8').tobytes())
    return h.hexdigest()


def job(key):
    r,a,i=key
    code,cfg,x,words=sample(*key)
    order=ORDERS[(i+CELLS.index((r,a)))%len(ORDERS)]
    digest=fingerprint(x,words)
    paths={}
    fits=[]
    for m in order:
        fn,cut=receiver(r,a,m,fits)
        paths[m]=decode((code,(cfg[0],fn,cfg[2]),x,words),(cut,cut))
        check_path(paths[m])
    return dict(key=key,observations=digest,order=order,paths=paths,solvers={'GLS':fits})


def validate(key,d):
    old=json.loads(previous.path(key).read_text())
    assert tuple(d['key'])==key and d['observations']==old['observations']
    assert list(d['paths'])==list(d['order']) and set(d['paths'])==set(METHODS)
    for m,h in d['paths'].items():
        check_path(h)
        if m in ('GLS','Ridge'):
            fields=('ok','errors','it','candidates','excluded','inner_errors')
            for x,y in zip(h,old['paths'][m],strict=True):
                assert all(x[k]==y[k] for k in fields),(key,m)
    assert len(d['solvers']['GLS'])==16


def main():
    RAW.mkdir(exist_ok=True)
    metadata=ROOT/'protocol.json'
    sig=protocol()
    if metadata.exists():assert sig==json.loads(metadata.read_text())
    else:
        assert not list(RAW.glob('*.json'))
        save(metadata,sig)
    jobs=[]
    for i in range(COUNT):
        for r,a in CELLS:
            key=(r,a,i)
            if path(key).exists():validate(key,json.loads(path(key).read_text()))
            else:jobs.append(key)
    if not jobs:return
    start=perf_counter()
    print('Starting',len(jobs),'matched blocks',flush=True)
    with ProcessPoolExecutor(WORKERS,mp_context=get_context('spawn'),initializer=init) as pool:
        todo={pool.submit(job,k):k for k in jobs}
        for n,f in enumerate(as_completed(todo),1):
            key=todo[f]
            d=f.result()
            validate(key,d)
            save(path(key),d)
            if n==1 or n%4==0:
                print(n,'/',len(todo),round(perf_counter()-start,2),'s',flush=True)
    save(ROOT/f'timing-{len(jobs)}.json',dict(wall_seconds=perf_counter()-start,n=len(jobs)))

if __name__=='__main__':main()
