"""Local paired experiment. One task per block, with verified baseline scores."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from functools import lru_cache
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
import numpy as np

from agp_to_ldpc import run as first
from agp_to_ldpc.checks import LOW
from fig14_all.depth import sample, code_for
from posterior_suite.run import save
from damped_agp_to_ldpc import run as posterior
from .decoder import decode

ROOT = Path(__file__).resolve().parent
RAW = ROOT/'raw'
MAIN = list(first.CELLS)
METHODS = first.DIRECT
COUNT = first.COUNT
WORKERS = 4
ROUNDS = 20
ITERS = first.LIMIT


def protocol():
    base=posterior.protocol()
    assert base==json.loads((posterior.ROOT/'protocol.json').read_text())
    files=[ROOT/'decoder.py',ROOT/'run.py',posterior.ROOT/'blocks.csv',posterior.ROOT/'continuous.csv']
    return dict(base=base, hashes={str(f.relative_to(ROOT.parent)):hashlib.sha256(f.read_bytes()).hexdigest()
                                  for f in files}, damping=.5, feedback='extrinsic', app=False,
                prune=False, rounds=ROUNDS, iters=ITERS, workers=WORKERS, low=list(map(list,LOW)))


@lru_cache(None)
def reference():
    lookup={}
    for name in ['blocks.csv','low_blocks.csv']:
        with (first.ROOT/name).open() as f:
            for row in csv.DictReader(f):
                m=row.get('method','Ridge')
                if m not in METHODS:continue
                key=int(row['r']),round(float(row['alpha'])*100),int(row['index']),m
                assert key not in lookup
                lookup[key]=row
    assert len(lookup)==(len(MAIN)*len(METHODS)+len(LOW))*COUNT
    return lookup


def init():
    code_for(0)
    reference()
    # Warm the scoring and LDPC code on data outside the test set.
    for r,a in MAIN:
        code,cfg,_,w=sample(r,a,9999)
        for m in METHODS:
            fn,_=first.old.receiver(r,a,m,[])
            fn(w[0])
    decode(code,w,cfg[1],max_rounds=2,max_iterations=1)


def path(key):
    r,a,i=key
    return RAW/f'{r:03}-{a:03}-{i:03}.json'


def order(key):
    if key[:2] in MAIN:
        return [m for m in first.order(key) if m in METHODS]
    return ['Ridge']


def monitor(truth, rows):
    idx=np.arange(len(truth))
    def collect(t, g, y, ok, n, prep, ldpc):
        # Validation and oracle diagnostics are outside the decoder clock.
        assert g.shape==(2048,256) and np.isfinite(g).all() and g.min()>=0
        assert np.max(abs(g.sum(axis=1)-1))<1e-10
        peak=g.argmax(1)
        actual=np.maximum(g[idx,truth],1e-12)
        rows.append(dict(step=t,iterations=int(n),parity=int(ok),errors=int((y!=truth).sum()),
                         before=int((peak!=truth).sum()),mean_maxprob=float(g[idx,peak].mean()),
                         logloss_bits=float(-np.log2(actual).mean()),
                         prep_s=prep,ldpc_s=ldpc,total_s=prep+ldpc))
    return collect


def validate(key,d):
    assert tuple(d['key'])==key and list(d['methods'])==order(key)
    previous=json.loads(posterior.path(key).read_text())
    assert d['digest']==previous['digest'] and order(key)==list(previous['methods'])
    for m,rows in d['methods'].items():
        ref=reference()[*key,m]
        for field in ('iterations','parity','before','errors','mean_maxprob','logloss_bits'):
            assert abs(rows[0][field]-previous['methods'][m][0][field])<1e-10
        assert ref['digest']==d['digest']
        assert 1<=len(rows)<=ROUNDS and (rows[-1]['parity'] or len(rows)==ROUNDS)
        for j,row in enumerate(rows,1):
            assert row['step']==j and 1<=row['iterations']<=ITERS
            assert (row['parity'] and j==len(rows)) or (not row['parity'] and row['iterations']==ITERS and row['errors']>0)
            assert 0<=row['errors']<=2048 and 0<=row['before']<=2048
            assert row['total_s']==row['prep_s']+row['ldpc_s'] and min(row['prep_s'],row['ldpc_s'])>0
        for field in ['iterations','parity','errors','before','mean_maxprob','logloss_bits']:
            assert abs(rows[0][field]-float(ref[field]))<1e-10,(key,m,field)


def job(key):
    r,a,_=key
    code,cfg,x,words=sample(*key)
    out=dict(key=key,digest=first.old.fingerprint(x,words),methods={})
    fits=[]
    for m in order(key):
        score=cfg[1] if m=='Ridge' else first.old.receiver(r,a,m,fits)[0]
        rows=[]
        decode(code,words,score,ROUNDS,ITERS,monitor(x,rows))
        out['methods'][m]=rows
    if (r,a) in MAIN:
        assert len(fits)==16 and max(g for _,g in fits)<=first.old.TOL
    validate(key,out)
    return out


def main():
    assert __debug__
    RAW.mkdir(exist_ok=True)
    sig=protocol()
    stamp=ROOT/'protocol.json'
    if stamp.exists():assert json.loads(stamp.read_text())==sig
    else:
        assert not list(RAW.glob('*.json'))
        save(stamp,sig)
    for name,cells in [('low',LOW),('main',MAIN)]:
        jobs=[]
        for i in range(COUNT):
            for r,a in cells:
                key=(r,a,i)
                if path(key).exists():validate(key,json.loads(path(key).read_text()))
                else:jobs.append(key)
        if not jobs:continue
        start=perf_counter()
        print(name,len(jobs),'blocks',flush=True)
        successes=0
        with ProcessPoolExecutor(WORKERS,mp_context=get_context('spawn'),initializer=init) as pool:
            todo={pool.submit(job,k):k for k in jobs}
            for n,f in enumerate(as_completed(todo),1):
                k=todo[f]
                row=f.result()
                validate(k,row)
                save(path(k),row)
                successes+=sum(h[0]['errors']>0 and h[-1]['errors']==0 for h in row['methods'].values())
                if n==1 or n%8==0:
                    print(name,n,'/',len(jobs),'rescued',successes, round(perf_counter()-start,1),'s',flush=True)
        save(ROOT/f'timing-{name}-{len(jobs)}.json',dict(wall_s=perf_counter()-start,blocks=len(jobs)))


if __name__=='__main__':main()
