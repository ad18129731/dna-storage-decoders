"""Fixed-sample paired CH-1 sweep. Each checkpoint contains a whole paired trial."""
import run as r
import fast
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter as clock
import argparse,json
s=r.s
ALPHAS=[105,110,115,120,125,130,135]
OUT=Path('raw')

def init():
    global code
    code=s.make_ldpc(2048,768,dv=2,seed=1,cache_dir='cache')
    fast.decode(code,np.eye(256)[np.zeros(2048,dtype=int)],1)
    rng=np.random.default_rng(919)
    config=r.model(115)
    words=[s.transmit(rng.integers(256,size=s.N),100,config[0],rng)]
    for method in ('full','agp'):
        fast.inner(words,config,method)

def trial(key):
    a,i=key
    path=OUT/f'{a}_{i:05}.json'
    config=r.model(a)
    seed=[7160453,a,i]
    rng=np.random.default_rng(seed)
    x=s.ldpc_encode(code,rng.integers(256,size=1280))
    assert s.ldpc_check(code,x)
    words=[s.transmit(row,100,config[0],rng) for row in x.reshape(-1,s.N)]
    runs={}
    for method in (['full','agp'] if i%2==0 else ['agp','full']):
        cache={}
        def attempt(prior=None,control=0):
            g,p,prep,app=fast.inner(words,config,method,prior,cache)
            t=clock()
            guess,ok,it,ext=fast.decode(code,g)
            ldpc=clock()-t
            assert np.isfinite(ext).all() and (ext>0).all() and np.allclose(ext.sum(1),1)
            return dict(seconds=prep+app+ldpc+control,prep=prep+control,app=app,ldpc=ldpc,
                        parity=bool(ok),errors=int((guess!=x).sum()),it=it,
                        candidates=float((p>0).sum(1).mean())),ext
        first,initial=attempt()
        weights=([1.,.5] if i%4<2 else [.5,1.]) if method=='full' else [.5]
        for w in weights:
            h=[first]
            feedback=None
            ext=initial
            while not h[-1]['parity'] and len(h)<20:
                t=clock()
                feedback=r.smooth(ext,feedback,w)
                rd,ext=attempt(feedback,clock()-t)
                h.append(rd)
            runs['AGP' if method=='agp' else ('Full' if w==1 else 'Damped')]=h
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(alpha=a/100,unit=i,seed=seed,cut=config[2]['agp'],runs=runs),allow_nan=False))
    temp.replace(path)
    return key,[(m,len(h),int(h[-1]['errors']>0)) for m,h in runs.items()]

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--count',type=int,default=200)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    OUT.mkdir(exist_ok=True)
    s.make_ldpc(2048,768,dv=2,seed=1,cache_dir='cache')
    jobs=[(a,i) for i in range(args.count) for a in ALPHAS if not (OUT/f'{a}_{i:05}.json').exists()]
    with ProcessPoolExecutor(args.workers,initializer=init) as pool:
        for f in as_completed([pool.submit(trial,job) for job in jobs]):
            print(f.result(),flush=True)
