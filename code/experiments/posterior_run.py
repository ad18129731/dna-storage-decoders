import csv,time,os
from pathlib import Path
from multiprocessing import get_context
import numpy as np
import study as s,fast
alphas=[105,110,115,120]
methods=['Full APP','D-APP','AGP','D-AGP']
root=Path('posterior')
def init():
    global code,models
    code=s.make_ldpc(2048,768,2,seed=0,cache_dir='cache')
    assert code['K']==1280
    models={a:s.setup(a/100,100) for a in alphas}
    x,w=sample(105,9999)
    for m in [0,2]:decode(m,105,x,w,1)
def sample(a,i):
    rng=np.random.default_rng([481203,a,i])
    x=s.ldpc_encode(code,rng.integers(256,size=1280))
    assert s.ldpc_check(code,x)
    return x,[s.transmit(row,100,models[a][0],rng) for row in x.reshape(-1,128)]
def decode(m,a,x,w,limit=20):
    mode='agp' if m>=2 else 'full'
    cache={}
    fb=None
    iters=0
    t=time.perf_counter()
    for rd in range(1,limit+1):
        g,_,_,_=fast.inner(w,models[a],mode,fb,cache)
        guess,ok,it,ext=fast.decode(code,g,20)
        iters+=it
        if rd==1:first=(int((guess!=x).sum()),it)
        if ok or rd==limit:break
        post=np.maximum(g,1e-12)*ext
        post/=post.sum(1,keepdims=True)
        if m%2:
            fb=np.sqrt(post if fb is None else fb*post)
            fb/=fb.sum(1,keepdims=True)
        else:fb=post
    elapsed=time.perf_counter()-t
    return [methods[m],elapsed,rd,iters,int((guess!=x).sum()),int(ok),*first]
def job(pair):
    a,i=pair
    x,w=sample(a,i)
    rows=[]
    for k in (0,1,3,2):
        m=(i+alphas.index(a)+k)%4
        rows.append([a,i,len(rows)+1,*decode(m,a,x,w)])
    return rows
if __name__=='__main__':
    path=root/'blocks.csv'
    done=set()
    if path.exists():
        with path.open() as f: done={(int(r['a100']),int(r['index'])) for r in csv.DictReader(f)}
    jobs=[(a,i) for i in range(100) for a in reversed(alphas) if (a,i) not in done]
    start=time.perf_counter()
    with path.open('a') as f,get_context('spawn').Pool(5,initializer=init) as pool:
        w=csv.writer(f)
        if not f.tell():w.writerow('a100 index order method seconds rounds iterations errors syndrome_zero first_errors first_iterations'.split())
        for j,rows in enumerate(pool.imap_unordered(job,jobs),1):
            w.writerows(rows);f.flush()
            if j%20==0 or j==len(jobs):print(j,len(jobs),round(time.perf_counter()-start,1),flush=True)
