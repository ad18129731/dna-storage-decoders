"""Paired local decoding with a shared round one per family, unchanged native math."""
import argparse
import hashlib
import json
import os
import platform
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter as clock
from . import ROOT, DESIGNS, METHODS

for key in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import fast
import study as s


def signature():
    files = ['posterior_suite/run.py', 'posterior_suite/__init__.py', 'kernels.so',
             'fast.py', 'ldpc_gf256.py', 'channel_sim.py', 'composite_alphabet.py',
             'study.py', 'tune.py', 'experiment.py']
    files += ['cache/ldpc_N2048_M768_dv2_s%d.npz' % seed for seed in (0, 1)]
    return dict(feedback='posterior', numpy=np.__version__, python=platform.python_version(),
                arch=platform.machine(), inputs={p:hashlib.sha256((ROOT.parent/p).read_bytes()).hexdigest()
                                               for p in files})


@lru_cache(None)
def code_for(seed):
    code = s.make_ldpc(2048,768,2,seed=seed,cache_dir=ROOT.parent/'cache')
    assert code['K'] == 1280
    fast.decode(code, np.eye(256)[np.zeros(2048,dtype=int)], 1)
    return code


@lru_cache(None)
def model(a):
    return s.setup(a / 100, 100)


def sample(key):
    design,a,i = key
    seed,prefix,_,_ = DESIGNS[design]
    code = code_for(seed)
    cfg = model(a)
    rng = np.random.default_rng([prefix,a,i])
    x = s.ldpc_encode(code,rng.integers(256,size=1280))
    assert s.ldpc_check(code,x)
    words = [s.transmit(row,100,cfg[0],rng) for row in x.reshape(16,128)]
    return code,cfg,x,words


def update(gamma, ext, previous, damp):
    # Same likelihood floor and arithmetic order as posterior_run.py.
    post = np.maximum(gamma, 1e-12) * ext
    post /= post.sum(1,keepdims=True)
    if damp:
        post = np.sqrt(post if previous is None else previous*post)
        post /= post.sum(1,keepdims=True)
    return post


def family(inputs, mode, damped_order=(False,True), limit=20):
    code,cfg,x,w = inputs
    cache = {}
    def step(prior,control):
        t = clock()
        g,_,prep,app = fast.inner(w,cfg,mode,prior,cache)
        mid = clock()
        y,ok,it,ext = fast.decode(code,g,20)
        stop = clock()
        row = dict(seconds=stop-t+control,prep=prep,app=app,ldpc=stop-mid,
                   feedback=control,errors=int((y!=x).sum()),parity=int(ok),iterations=it)
        return row,g,ext
    first,g0,e0 = step(None,0.)
    result = {}
    for damp in damped_order:
        # No feedback exists until a second round. Reuse only read-derived
        # cache entries and the immutable first result. Each prior starts afresh.
        path,g,e,prior = [first],g0,e0,None
        while not path[-1]['parity'] and len(path)<limit:
            t = clock()
            prior = update(g,e,prior,damp)
            row,g,e = step(prior,clock()-t)
            path.append(row)
        result[METHODS[(2 if mode=='agp' else 0)+int(damp)]] = path
    return result


def init():
    inputs = sample(('fig14',105,9999))
    for mode in ('full','agp'):
        family(inputs,mode,limit=1)


def job(key):
    design,a,i = key
    inputs = sample(key)
    start = clock()
    paths = {}
    offset = i + DESIGNS[design][2].index(a)
    for mode in (('full','agp') if offset%2==0 else ('agp','full')):
        paths.update(family(inputs,mode,(False,True) if (offset//2)%2==0 else (True,False)))
    return dict(design=design,a100=a,index=i,feedback='posterior',cut=float(inputs[1][2]['agp']),
                compute_s=clock()-start,paths=paths)


def check(key,data):
    if (data['design'],data['a100'],data['index']) != key or data['feedback']!='posterior':
        raise ValueError(f'Checkpoint key or feedback mismatch at {key}')
    paths=data['paths']
    assert set(paths)==set(METHODS)
    for u,v in (METHODS[:2],METHODS[2:]):
        assert paths[u][0]==paths[v][0]
    for path in paths.values():
        assert 1<=len(path)<=20 and (path[-1]['parity'] or len(path)==20)
        for j,row in enumerate(path):
            assert row['seconds']>0 and np.isfinite(row['seconds']) and 1<=row['iterations']<=20
            assert row['parity'] in (0,1) and (not row['parity'] or j==len(path)-1)
            assert row['parity'] or (row['iterations']==20 and row['errors']>0)
            assert 0<=row['errors']<=2048 and (row['feedback']==0)==(j==0)


def checkpoint(key):
    design,a,i = key
    return ROOT/'raw'/f'{design}-{a}-{i:03d}.json'


def save(path,data):
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False)+'\n')
    tmp.replace(path)


def main(designs=('low','fig14'),workers=5):
    if not __debug__:
        raise RuntimeError('Validation must be enabled')
    raw=ROOT/'raw'
    raw.mkdir(exist_ok=True)
    for seed in (0,1):
        s.make_ldpc(2048,768,2,seed=seed,cache_dir=ROOT.parent/'cache')
    manifest=raw/'protocol.json'
    sig=signature()
    if manifest.exists():
        if json.loads(manifest.read_text())!=sig:
            raise RuntimeError('Changed implementation or inputs. Keep the existing raw data separate.')
    elif any(raw.glob('*.json')):
        raise RuntimeError('Missing protocol for existing checkpoints')
    else:
        save(manifest,sig)
    jobs=[]
    for name in designs:
        _,_,scales,n=DESIGNS[name]
        for i in range(n):
            for a in reversed(scales):
                key=name,a,i
                p=checkpoint(key)
                if p.exists():
                    check(key,json.loads(p.read_text()))
                else:
                    jobs.append(key)
    if not jobs:
        print('All requested checkpoints verified.')
        return
    start=clock()
    with get_context('spawn').Pool(workers,initializer=init) as pool:
        for j,data in enumerate(pool.imap_unordered(job,jobs),1):
            key=data['design'],data['a100'],data['index']
            check(key,data)
            save(checkpoint(key),data)
            if j%50==0 or j==len(jobs):
                print(f'{j}/{len(jobs)} paired blocks, {clock()-start:.1f} seconds',flush=True)
    save(ROOT/'last_run.json',dict(workers=workers,designs=designs,new_pairs=len(jobs),
                                   wall_s=clock()-start))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=5)
    parser.add_argument('--design',choices=['low','fig14','both'],default='both')
    opt=parser.parse_args()
    main(('low','fig14') if opt.design=='both' else (opt.design,),opt.workers)
