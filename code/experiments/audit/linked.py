from ast import literal_eval
from pathlib import Path
from multiprocessing import get_context
from functools import lru_cache
import numpy as np,study as s,fast
root=Path(__file__).parent
@lru_cache(None)
def model(a):return s.setup(a/100,100)
def trial(row):
    (a,i),runs=row
    code=s.make_ldpc(2048,768,2,1,'cache')
    rng=np.random.default_rng([7160453,a,i])
    x=s.ldpc_encode(code,rng.integers(256,size=1280))
    config=model(a)
    w=[s.transmit(y,100,config[0],rng) for y in x.reshape(-1,128)]
    results=[]
    for name,n,fail in runs:
        fb=None
        for rd in range(1,21):
            g,*_=fast.inner(w,config,'agp' if name=='AGP' else 'full',fb)
            y,ok,it,ext=fast.decode(code,g)
            if ok:break
            if name=='Full':fb=ext
            else:
                fb=np.sqrt(ext if fb is None else fb*ext)
                fb/=fb.sum(1,keepdims=True)
        results.append((name,rd,int((x!=y).any())))
    return a,i,results,results==runs
if __name__=='__main__':
    rows=[literal_eval(r) for r in (root/'linked.txt').read_text().splitlines()]
    with get_context('spawn').Pool(3) as pool:
        for row in pool.imap_unordered(trial,rows[::-1]):print(row,flush=True)
