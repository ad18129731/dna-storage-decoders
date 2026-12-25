"""Matched iterative decoders, AGP sensitivity and independent validation."""
import study as s
import numpy as np
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
from pathlib import Path
from time import perf_counter as clock
import argparse,json

ALPHAS = [120,115,110,105,100,80]

@lru_cache(None)
def model(a):
    return s.setup(a/100,100)

def init():
    global code
    code = s.make_ldpc(2048,768,dv=2,seed=1,cache_dir='cache')
    assert code['K']==1280
    s.ldpc_decode(code,np.eye(256)[np.zeros(2048,dtype=int)],max_iter=1)
    rng = np.random.default_rng(132)
    y = s.transmit(rng.integers(256,size=s.N),100,model(100)[0],rng)
    for m in s.PRIMARY:
        s.inner([y],model(100),m)

def smooth(ext,old,weight):
    if weight==1:
        return ext
    if weight==.5:
        p = np.sqrt(ext if old is None else old*ext)
    else:
        p = ext**weight
        if old is not None:
            p *= old**(1-weight)
    return p/p.sum(1,keepdims=True)

def trial(job):
    stage,a,i = job
    path = Path('raw')/stage/f'{a}_{i}.json'
    if path.exists():
        return
    config = model(a)
    seed = [2849135 if stage=='sweep' else 8937221,a,i]
    rng = np.random.default_rng(seed)
    x = s.ldpc_encode(code,rng.integers(256,size=code['K']))
    assert s.ldpc_check(code,x)
    words = [s.transmit(row,100,config[0],rng) for row in x.reshape(-1,s.N)]
    cache = {}
    def attempt(method,feedback=None,control=0.):
        gamma,prior,prep,app = s.inner(words,config,method,feedback,cache)
        t = clock()
        guess,ok,it,ext = s.ldpc_decode(code,gamma,max_iter=20)
        ldpc = clock()-t
        assert ok==s.ldpc_check(code,guess)
        assert np.allclose(ext.sum(1),1) and (ext>0).all()
        n = np.arange(len(x))
        rate = 8+np.log2(np.maximum(gamma[n,x],1e-12)).mean()
        return dict(method=method,k=float((prior>0).sum(1).mean()),prep=prep+control,app=app,
            ldpc=ldpc,seconds=control+prep+app+ldpc,parity=bool(ok),errors=int((guess!=x).sum()),
            iterations=int(it),excluded=int((prior[n,x%prior.shape[1]]==0).sum()),rate_s1=rate),ext
    methods = list(s.PRIMARY) if stage=='matched' else ['agp']
    if i%6>=3:
        methods.reverse()
    methods = methods[i%3:]+methods[:i%3] if len(methods)>1 else methods
    runs = {}
    for m in methods:
        # Damping starts on the first retry. Charge the shared first round to all variants.
        first,initial = attempt(m)
        weights = {'matched':[1.,.5],'sweep':[.25,.5,.75,1.],'extra':[.5]}[stage]
        np.random.default_rng([i,a,942]).shuffle(weights)
        for w in weights:
            hist = [first]
            old,ext = None,initial
            while not hist[-1]['parity'] and len(hist)<4:
                t = clock()
                old = smooth(ext,old,w)
                control = clock()-t
                rd,ext = attempt(m,old,control)
                hist.append(rd)
            runs[f'{m}_{w}'] = hist
    data = dict(stage=stage,seed=seed,alpha=a/100,unit=i,threshold=config[2]['agp'],runs=runs)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False))
    tmp.replace(path)
    return stage,a,i,[k for k,v in runs.items() if v[-1]['errors']]

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--matched',type=int,default=12)
    p.add_argument('--total',type=int,default=30)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    assert args.total>=args.matched>=1
    s.make_ldpc(2048,768,dv=2,seed=1,cache_dir='cache')
    jobs=[]
    for stage,units in [('matched',range(args.matched)),('sweep',range(6)),('extra',range(args.matched,args.total))]:
        folder=Path('raw')/stage
        folder.mkdir(exist_ok=True,parents=True)
        for i in units:
            for a in ALPHAS:
                if not (folder/f'{a}_{i}.json').exists():
                    jobs.append((stage,a,i))
    with ProcessPoolExecutor(args.workers,initializer=init) as pool:
        tasks = [pool.submit(trial,j) for j in jobs]
        for task in as_completed(tasks):
            print(task.result(),flush=True)
