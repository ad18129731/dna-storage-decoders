"""Paired timing and BLER. Measure the common full restart sequence once per block."""
import study as s
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import json,time,sys

OUT = Path('raw')
@lru_cache(None)
def model(a):
    return s.setup(a/100,100)

def init():
    global code
    code = s.make_ldpc(2048,768,dv=2,seed=1,cache_dir='cache')
    s.ldpc_decode(code,np.eye(256)[np.zeros(2048,dtype=int)],max_iter=1)
    rng = np.random.default_rng(132)
    y = s.transmit(rng.integers(256,size=s.N),100,model(100)[0],rng)
    for m in s.PRIMARY:
        s.inner([y],model(100),m)

def trial(pair):
    a,i = pair
    path = OUT/f'{a}_{i}.json'
    if path.exists():
        return path.name
    config = model(a)
    seed = [2849135,a,i]
    rng = np.random.default_rng(seed)
    x = s.ldpc_encode(code,rng.integers(256,size=code['K']))
    assert s.ldpc_check(code,x)
    words = [s.transmit(row,100,config[0],rng) for row in x.reshape(-1,s.N)]
    def attempt(m,feedback=None):
        gamma,_,prep,app = s.inner(words,config,m,feedback)
        start = time.perf_counter()
        guess,ok,it,ext = s.ldpc_decode(code,gamma,max_iter=20)
        ldpc = time.perf_counter()-start
        assert ok==s.ldpc_check(code,guess)
        return dict(method=m,prep=prep,app=app,ldpc=ldpc,seconds=prep+app+ldpc,
                    parity=bool(ok),errors=int((guess!=x).sum()),iterations=int(it)),ext
    order = list(s.PRIMARY)
    if i%6>=3:
        order.reverse()
    k = i%3
    order = order[k:]+order[:k]
    runs = {}
    for m in order:
        first,ext = attempt(m)
        runs[m] = [first]
        if m=='full':
            while not runs[m][-1]['parity'] and len(runs[m])<4:
                rd,ext = attempt(m,ext)
                runs[m].append(rd)
    # Same fallback as study.decode. Restore uniform priors, then full feedback.
    for m in ('agp','gd64'):
        if not runs[m][0]['parity']:
            runs[m].extend(runs['full'][:3])
    record = dict(seed=seed,alpha=a/100,unit=i,order=order,cuts=config[2],runs=runs)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(record,allow_nan=False))
    tmp.replace(path)
    return path.name,[(m,len(v),v[-1]['errors']) for m,v in runs.items()]

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    count = int(sys.argv[1]) if len(sys.argv)>1 else 6
    jobs = [(a,i) for i in range(count) for a in (120,115,110,105,100,80)]
    with ProcessPoolExecutor(4,initializer=init) as pool:
        for summary in pool.map(trial,jobs):
            print(summary,flush=True)
