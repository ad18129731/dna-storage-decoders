"""Run matched soft-input ablations and a separately timed APP control."""
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
import numpy as np
from direct_gls import run as old
from fig14_all.depth import sample, config, code_for, install, fast
from posterior_suite.run import save
from tune import keep
from .decoder import bypass_app

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'raw'
CELLS = old.CELLS
DIRECT = old.METHODS
CONTROL = 'Ridge + APP'
METHODS = (*DIRECT,CONTROL)
COUNT = old.COUNT
WORKERS = 4
LIMIT = 20


def protocol():
    base = old.protocol()
    assert base == json.loads((old.ROOT/'protocol.json').read_text())
    return dict(base=base,workers=WORKERS,methods=list(METHODS),ldpc_iterations=LIMIT,
                files={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
                       for f in ['decoder.py','run.py']})


def init():
    # Only the control needs the APP adapter. Warm each receiver on non-study data.
    install()
    code_for(0)
    for r,a in CELLS:
        config(r,a)
        old.params(r,a)
        old.compact(r,a)
        old.design(r,a)
    for r,a in CELLS[::2]:
        code,cfg,_,words=sample(r,a,9999)
        for m in DIRECT:
            fn,_=old.receiver(r,a,m,[])
            fn(words[0])
        fast.inner(words[:1],cfg,'agp')


def with_app(code,words,cfg):
    start=perf_counter()
    gamma,*_=fast.inner(words,cfg,'agp')
    mid=perf_counter()
    y,ok,it,_=fast.decode(code,gamma,LIMIT)
    stop=perf_counter()
    return y,ok,it,gamma,mid-start,stop-mid


def metrics(result,x):
    # Evaluation starts only after the decoder timer has stopped.
    y,ok,it,g,est,ldpc=result
    assert g.shape==(2048,256) and np.isfinite(g).all() and g.min()>=0
    np.testing.assert_allclose(g.sum(axis=1),1,rtol=0,atol=2e-10)
    before=g.argmax(1)
    actual=np.maximum(g[np.arange(len(x)),x],1e-12)
    return dict(iterations=int(it),parity=int(ok),errors=int((y!=x).sum()),
                before=int((before!=x).sum()),changed=int((before!=y).sum()),
                fixed=int(((before!=x)&(y==x)).sum()),lost=int(((before==x)&(y!=x)).sum()),
                logloss_bits=float(-np.log2(actual).mean()),
                mean_maxprob=float(g.max(axis=1).mean()),
                estimate_s=est,ldpc_s=ldpc,total_s=est+ldpc)


def path(key):
    return RAW/old.path(key).name


def order(key):
    r,a,i=key
    j=CELLS.index((r,a))
    methods=list(old.ORDERS[(i+j)%len(old.ORDERS)])
    # All 24 permutations of the four direct methods per setting.
    # Split the control evenly before and after the four methods.
    methods.insert(0 if (i+j)%2==0 else 4,CONTROL)
    return methods


def job(key):
    code,cfg,x,words=sample(*key)
    r,a,_=key
    digest=old.fingerprint(x,words)
    base=json.loads(old.path(key).read_text())
    assert base['observations']==digest
    out={}
    fits=[]
    for m in order(key):
        if m==CONTROL:
            result=with_app(code,words,cfg)
        else:
            fn,cut=old.receiver(r,a,m,fits)
            result=bypass_app(code,words,fn,LIMIT)
            # Reconstruct the earlier Q97 mask purely to audit the input scores.
            # This mask never enters the LDPC computation.
            d=-np.log(np.maximum(result[3],np.finfo(float).tiny))
            mask=keep(d,cut)
            before=base['paths'][m][0]
            assert int(mask.sum())==before['candidates']
            assert int((~mask[np.arange(len(x)),x]).sum())==before['excluded']
        out[m]=metrics(result,x)
    assert len(fits)==16 and max(gap for _,gap in fits)<=old.TOL
    return dict(key=key,observations=digest,methods=out)


def validate(key,row):
    assert tuple(row['key'])==key and list(row['methods'])==order(key)
    ref=json.loads(old.path(key).read_text())
    assert ref['observations']==row['observations']
    for m,v in row['methods'].items():
        assert 0<=v['errors']<=2048 and v['errors']==v['before']-v['fixed']+v['lost']
        assert 1<=v['iterations']<=LIMIT and (v['parity'] or v['iterations']==LIMIT)
        assert v['parity'] or v['errors']>0
        assert v['total_s']==v['ldpc_s']+v['estimate_s'] and min(v['estimate_s'],v['ldpc_s'])>0
        if m==CONTROL:
            baseline=ref['paths']['Ridge'][0]
            assert (v['errors'],v['before'],v['iterations'],v['parity'])==(
                baseline['errors'],baseline['inner_errors'],baseline['it'],baseline['ok'])


def main():
    assert __debug__
    RAW.mkdir(exist_ok=True)
    stamp=ROOT/'protocol.json'
    sig=protocol()
    if stamp.exists():
        assert json.loads(stamp.read_text())==sig
    else:
        assert not list(RAW.glob('*.json'))
        save(stamp,sig)
    jobs=[]
    for i in range(COUNT):
        for r,a in CELLS:
            key=(r,a,i)
            if path(key).exists():
                validate(key,json.loads(path(key).read_text()))
            else:
                jobs.append(key)
    if not jobs:return
    start=perf_counter()
    with ProcessPoolExecutor(WORKERS,mp_context=get_context('spawn'),initializer=init) as pool:
        todo={pool.submit(job,k):k for k in jobs}
        for n,f in enumerate(as_completed(todo),1):
            k=todo[f]
            row=f.result()
            validate(k,row)
            save(path(k),row)
            if n==1 or n%12==0:
                print(n,'/',len(jobs),round(perf_counter()-start,2),'s',flush=True)
    save(ROOT/f'timing-{len(jobs)}.json',dict(wall_s=perf_counter()-start,n=len(jobs)))


if __name__=='__main__':main()
