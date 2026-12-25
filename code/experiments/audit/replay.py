"""Explicitly separate both return rules, with a shared first pass.
Run from the project root using PYTHONPATH=. and one BLAS thread."""
import csv, numpy as np
from multiprocessing import get_context
from pathlib import Path
import fast, study as s
import posterior_run as original
out=Path(__file__).parent
def init():
    global code,models
    code=s.make_ldpc(2048,768,2,seed=0,cache_dir='cache')
    models={a:s.setup(a/100,100) for a in original.alphas}
def trial(pair):
    a,i=pair
    rng=np.random.default_rng([481203,a,i])
    x=s.ldpc_encode(code,rng.integers(256,size=1280))
    assert s.ldpc_check(code,x)
    w=[s.transmit(row,100,models[a][0],rng) for row in x.reshape(16,128)]
    rows=[]
    for mode,names in [('full',original.methods[:2]),('agp',original.methods[2:])]:
        def step(prior):
            g,p,*_=fast.inner(w,models[a],mode,prior,{})
            y,ok,it,e=fast.decode(code,g)
            assert np.all(e>0) and np.allclose(e.sum(1),1)
            post=e*np.maximum(1e-12,g)
            post/=post.sum(1,keepdims=True)
            assert np.array_equal(post.argmax(1),y)
            return int(np.count_nonzero(x!=y)),int(ok),it,e,post
        first=step(None)
        for damp,name in enumerate(names):
            for idx,rule in enumerate(('extrinsic','posterior')):
                err,ok,it,ext,post=first
                total=it
                path=[err]
                old=None
                while not ok and len(path)<20:
                    msg=(ext,post)[idx]
                    if damp:
                        msg=np.sqrt(msg if old is None else old*msg)
                        msg/=msg.sum(1,keepdims=True)
                    old=msg
                    err,ok,it,ext,post=step(msg)
                    total+=it
                    path.append(err)
                rows.append([a,i,name,rule,err,ok,len(path),total,first[0],first[2],' '.join(map(str,path))])
    return rows
if __name__=='__main__':
    jobs=[(a,i) for i in range(12) for a in reversed(original.alphas)]
    with (out/'replay.csv').open('w') as f,get_context('spawn').Pool(4,initializer=init) as pool:
        w=csv.writer(f)
        w.writerow('a100 index method feedback errors syndrome_zero rounds iterations first_errors first_iterations path'.split())
        for j,rows in enumerate(pool.imap_unordered(trial,jobs),1):
            w.writerows(rows);f.flush()
            print('completed',j,flush=True)
