"""Factorial ablation of the two operations that distinguish D-AGP from D-APP."""
import os
for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key] = '1'
import ctypes as ct
import json
import hashlib
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
import numpy as np
import fast
import study as s
from tune import keep
from posterior_suite.run import code_for, update, save

ROOT = Path(__file__).resolve().parent
ARMS = {'D-APP':(False,False), 'Output only':(False,True),
        'Alignment only':(True,False), 'D-AGP':(True,True)}
SCALES = (120,130)
COUNT = 16
WORKERS = 5
PREFIX = 840275

@lru_cache(None)
def config(a):
    return s.setup(a/100,100)

@lru_cache(None)
def full_output_kernel():
    library = ct.CDLL(str(ROOT/'full_output.so'))
    fn = library.app
    fn.argtypes = fast.lib.app.argtypes
    fn.restype = None
    return fn


def inner(words, cfg, arm, prior, cache):
    align, truncate = ARMS[arm]
    cp, distance, cuts = cfg
    start = perf_counter()
    if 'packed' not in cache:
        cache['packed'] = fast.pack(words)
    y, lengths = cache['packed']
    p = np.full((2048,256),1/256) if prior is None else prior
    mask = np.ones_like(p,dtype=bool)
    if align or truncate:
        if 'd' not in cache:
            cache['d'] = np.vstack([distance(w) for w in words])
        d = cache['d']
        if prior is not None:
            score = d - np.log(p)
            d = score + np.logaddexp.reduce(-score,axis=1,keepdims=True)
        mask = keep(d,cuts['agp'])
    if align:
        p = p * mask
        p /= p.sum(1,keepdims=True)
    sub = np.ascontiguousarray(cp['p_sub'],np.float64)
    fn = full_output_kernel() if align and not truncate else fast.lib.app
    g = np.zeros((2048,256),np.float64)
    mid = perf_counter()
    for j, (u,l,pr) in enumerate(zip(y,lengths,p.reshape(-1,128,256))):
        pr = np.ascontiguousarray(pr,np.float64)
        out = g[j*128:(j+1)*128]
        fn(u.ctypes.data,l.ctypes.data,s.W41.ctypes.data,pr.ctypes.data,sub.ctypes.data,
           cp['Dmin'],cp['Dmax'],cp['p_ins'],cp['p_del'],out.ctypes.data)
    if truncate:
        if not align:
            g *= mask
            assert np.all(g.sum(1)>0)
            g /= g.sum(1,keepdims=True)
        count = (~mask).sum(1,keepdims=True)
        g = np.where(mask,g*np.where(count,.99,1),.01/np.maximum(count,1))
    end = perf_counter()
    assert np.allclose(g.sum(1),1) and np.all(np.isfinite(g))
    return g,mask,mid-start,end-mid


def step(code,words,cfg,x,arm,prior,cache,previous_errors=None):
    start = perf_counter()
    g, mask, prep, app = inner(words,cfg,arm,prior,cache)
    mid = perf_counter()
    y, ok, it, ext = fast.decode(code,g,20)
    end = perf_counter()
    idx = np.arange(len(x))
    wrong = g.argmax(1)!=x
    errors = y!=x
    omitted = ~mask[idx,x]
    retained = ~omitted
    true = g[idx,x]
    post = np.maximum(g,1e-12)*ext
    post /= post.sum(1,keepdims=True)
    row = dict(seconds=end-start,prep=prep,app=app,ldpc=end-mid,iterations=it,
               parity=int(ok),errors=int(errors.sum()),inner_errors=int(wrong.sum()),
               wrong_conf_sum=float(g.max(1)[wrong].sum()),
               wrong_confident=int((wrong & (g.max(1)>.9)).sum()),
               nll=float(-np.log(np.maximum(true,1e-12)).mean()),
               post_nll=float(-np.log(np.maximum(post[idx,x],1e-12)).mean()),
               entropy=float(-(g*np.log(np.maximum(g,1e-300))).sum(1).mean()),
               candidates=float(mask.sum(1).mean()),omitted=int(omitted.sum()),
               omitted_errors=int((omitted & errors).sum()),
               retained_nll_sum=float(-np.log(np.maximum(true[retained],1e-12)).sum()))
    if previous_errors is not None:
        row.update(corrected=int((previous_errors & ~errors).sum()),new_errors=int((~previous_errors & errors).sum()))
    return row,g,ext,errors


def next_prior(g,ext,prior,kind):
    if kind=='posterior': return update(g,ext,prior,True)
    # Standard damped extrinsic protocol (no direct inner evidence in return).
    p = np.sqrt(ext if prior is None else prior*ext)
    return p/p.sum(1,keepdims=True)


def one_arm(inputs,arm,protocol_order):
    code,cfg,x,words = inputs
    cache={}
    first,g0,e0,err0 = step(code,words,cfg,x,arm,None,cache)
    paths={}
    for kind in protocol_order:
        p=None
        g,e,err=g0,e0,err0
        rows=[first]
        while len(rows)<20 and not rows[-1]['parity']:
            start=perf_counter()
            p=next_prior(g,e,p,kind)
            feedback=perf_counter()-start
            row,g,e,err=step(code,words,cfg,x,arm,p,cache,err)
            row['seconds']+=feedback
            rows.append(row)
        paths[kind] = rows
    return paths


def sample(a,i):
    code=code_for(0)
    cfg=config(a)
    rng=np.random.default_rng([PREFIX,a,i])
    x=s.ldpc_encode(code,rng.integers(256,size=1280))
    words=[s.transmit(row,100,cfg[0],rng) for row in x.reshape(16,128)]
    return code,cfg,x,words


def verify():
    code,cfg,x,w=sample(SCALES[0],9999)
    g,mask,*_=inner(w,cfg,'D-AGP',None,{})
    expected,p,*_=fast.inner(w,cfg,'agp')
    assert np.array_equal(mask,p>0) and np.allclose(g,expected,rtol=0,atol=1e-14)
    full,*_=inner(w,cfg,'D-APP',None,{})
    fullref,*_=fast.inner(w,cfg,'full')
    assert np.allclose(full,fullref,rtol=0,atol=1e-14)
    a,m,*_=inner(w,cfg,'Alignment only',None,{})
    assert np.array_equal(m,mask)
    a *= m
    a /= a.sum(1,keepdims=True)
    count=(~m).sum(1,keepdims=True)
    a=np.where(m,a*np.where(count,.99,1),.01/np.maximum(count,1))
    assert np.allclose(a,g,rtol=0,atol=1e-13)
    # Exercise actual feedback masks too.
    _,_,_,e=fast.decode(code,g,20)
    p=next_prior(g,e,None,'posterior')
    for arm,mode in [('D-AGP','agp'),('D-APP','full')]:
        actual,*_=inner(w,cfg,arm,p,{})
        expected,*_=fast.inner(w,cfg,mode,p,{})
        assert np.allclose(actual,expected,rtol=0,atol=1e-13)
    print('Validated specialized APP output and original arms, including feedback.',flush=True)


def trial(key):
    a,i=key
    inputs=sample(a,i)
    arms=list(ARMS)
    order=[arms[(i+j)%len(arms)] for j in (0,1,3,2)]
    protocols=('posterior','extrinsic') if i%2==0 else ('extrinsic','posterior')
    return dict(alpha=a,index=i,paths={arm:one_arm(inputs,arm,protocols) for arm in order})


def main():
    verify()
    raw=ROOT/'raw';raw.mkdir(exist_ok=True)
    files=['kernels.cpp','kernels.so','fast.py','study.py','tune.py','experiment.py','ldpc_gf256.py','composite_alphabet.py','channel_sim.py','cache/ldpc_N2048_M768_dv2_s0.npz','dagp_mechanism/run.py','dagp_mechanism/full_output.so']
    manifest=dict(scales=SCALES,count=COUNT,prefix=PREFIX,workers=WORKERS,python=platform.python_version(),numpy=np.__version__,hashes={f:hashlib.sha256((ROOT.parent/f).read_bytes()).hexdigest() for f in files})
    manifest=json.loads(json.dumps(manifest))
    path=ROOT/'protocol.json'
    if path.exists(): assert json.loads(path.read_text())==manifest
    else: save(path,manifest)
    keys=[(a,i) for i in range(COUNT) for a in SCALES]
    pending=[k for k in keys if not (raw/('%d-%03d.json'%k)).exists()]
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS,mp_context=get_context('spawn')) as pool:
        jobs={pool.submit(trial,k):k for k in pending}
        for n,f in enumerate(as_completed(jobs),1):
            key=jobs[f];data=f.result()
            save(raw/('%d-%03d.json'%key),data)
            print(f'{n}/{len(pending)} blocks, {perf_counter()-start:.1f}s',flush=True)

if __name__=='__main__': main()
