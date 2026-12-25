"""Paired timing and BLER. Keep each decoder active across all rounds."""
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
    cache = {}
    def attempt(ext=None,minimum=1,target=None):
        gamma,prior,prep,app = s.inner(words,config,'agp',ext,cache,minimum,target)
        start = time.perf_counter()
        guess,ok,it,new = s.ldpc_decode(code,gamma,max_iter=20)
        ldpc = time.perf_counter()-start
        from ldpc_gf256 import gf_mul,gf_xor_cols
        start = time.perf_counter()
        products = gf_mul(code['coef'],guess[code['edge_var']])
        failed = gf_xor_cols(np.append(products,0)[code['chk_edges']]).ravel()!=0
        monitor = time.perf_counter()-start
        assert ok == (not failed.any())
        size = (prior>0).sum(1)
        assert size.min()>=minimum
        row = dict(k=float(size.mean()),smallest=int(size.min()),prep=prep,app=app,ldpc=ldpc,
                   seconds=prep+app+ldpc,monitor=monitor,checks=int(failed.sum()),iterations=int(it),
                   errors=int((guess!=x).sum()),targeted=int(target.sum()) if target is not None else 0,
                   excluded=int((prior[np.arange(len(x)),x]==0).sum()))
        return row,new,failed

    # Reuse identical computations across policies, charging their elapsed time to each.
    first = attempt()
    plain = [first]
    order = ['agp','min8','damped','expand']
    np.random.default_rng([a,i,456]).shuffle(order)
    runs = {}
    for mode in order:
        hist = []
        previous = None
        result = first
        for j in range(4):
            row,ext,bad = result
            entry = row.copy()
            if mode=='expand':
                entry['seconds'] += row['monitor']
            hist.append(entry)
            if not bad.any() or j==3:
                break
            start = time.perf_counter()
            target = None
            if mode=='expand' and j>=1 and row['checks']>=hist[-2]['checks']:
                target = np.zeros(len(x),dtype=bool)
                target[code['edge_var'][bad[code['edge_chk']]]] = True
                target = target.reshape(-1,s.N)
            if mode=='damped':
                ext = np.sqrt(ext if previous is None else previous*ext)
                ext /= ext.sum(1,keepdims=True)
                previous = ext
            entry['control'] = time.perf_counter()-start
            entry['seconds'] += entry['control']
            if mode=='agp' or (mode=='expand' and target is None and not any(z['targeted'] for z in hist)):
                if len(plain)<=j+1:
                    plain.append(attempt(ext))
                result = plain[j+1]
            else:
                result = attempt(ext,8 if mode=='min8' else 1,target)
        runs[mode] = hist
    record = dict(seed=seed,alpha=a/100,unit=i,order=order,cuts=config[2],runs=runs)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(record,allow_nan=False))
    tmp.replace(path)
    return path.name,[(m,len(v),v[-1]['errors']) for m,v in runs.items()]

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    jobs = [(a,i) for i in range(6) for a in (120,115,110,105,100,80)]
    with ProcessPoolExecutor(4,initializer=init) as pool:
        for summary in pool.map(trial,jobs):
            print(summary,flush=True)
