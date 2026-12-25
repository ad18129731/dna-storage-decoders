import os,csv,sys,time
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import fast,study as s
from channel_sim import channel_params

def init():
    global code
    code=s.make_ldpc(2048,768,2,seed=0,cache_dir='cache')
    assert code['K']==1280

def run(pair):
    a,i=pair
    rng=np.random.default_rng([0,a,i])
    cp=channel_params(1,a/100,128)
    x=s.ldpc_encode(code,rng.integers(256,size=1280))
    assert s.ldpc_check(code,x)
    words=[s.transmit(row,100,cp,rng) for row in x.reshape(-1,128)]
    cache={}
    fb=None
    iterations=0
    start=time.perf_counter()
    for rd in range(1,21):
        g,_,_,_=fast.inner(words,(cp,None,None),'full',fb,cache)
        guess,ok,it,fb=fast.decode(code,g,20)
        iterations+=it
        if ok: break
        assert (fb>0).all() and np.isfinite(fb).all()
    return a,i,int((guess!=x).sum()),int(ok),rd,iterations,time.perf_counter()-start

if __name__=='__main__':
    init()
    path=Path('fig14/trials.csv')
    done=set()
    if path.exists():
        with path.open() as f: done={(int(r['a100']),int(r['index'])) for r in csv.DictReader(f)}
    jobs=[(a,i) for i in range(int(sys.argv[1])) for a in (110,105,100,95,90) if (a,i) not in done]
    with path.open('a') as f,get_context('spawn').Pool(5,initializer=init) as pool:
        w=csv.writer(f)
        if not done:w.writerow('a100 index errors syndrome_zero rounds iterations seconds'.split())
        for k,row in enumerate(pool.imap_unordered(run,jobs),1):
            w.writerow(row); f.flush()
            if k%50==0:print(k,len(jobs),flush=True)
