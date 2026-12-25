"""Positive controls on low-error data, a longer LDPC budget and implementation checks."""
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from multiprocessing import get_context
import numpy as np
from ldpc_gf256 import ldpc_decode
from .run import ROOT, CELLS, LIMIT, COUNT, WORKERS, sample, metrics, path, old, protocol
from .decoder import bypass_app

LOW = [(50,a) for a in (0,10,20)] + [(100,a) for a in (0,10,15,16,17,18,20)]


def write(name,rows):
    with (ROOT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def trial(request):
    r,a,i,n=request
    code,cfg,x,words=sample(r,a,i)
    result=bypass_app(code, words, cfg[1], n)
    v=metrics(result,x)
    assert v['parity'] or v['iterations']==n
    digest=old.fingerprint(x,words)
    if (r,a) in CELLS:
        base=json.loads(path((r,a,i)).read_text())
        assert base['observations']==digest
        assert base['methods']['Ridge']['before']==v['before']
    return dict(r=r,alpha=a/100,index=i,limit=n,digest=digest,failed=int(v['errors']>0),**v)


def verify():
    checks=[]
    for r,a in [(50,85),(100,15)]:
        code,cfg,x,words=sample(r,a,0)
        y,ok,it,g,_,_=bypass_app(code,words,cfg[1])
        # Normalize each 256-vector independently in log space and compare.
        d=np.stack([cfg[1](word) for word in words]).reshape(2048,256)
        ref=np.exp(-d - np.logaddexp.reduce(-d,axis=1,keepdims=True))
        np.testing.assert_allclose(g,ref,rtol=2e-12,atol=1e-14)
        y2,ok2,it2,_=ldpc_decode(code,ref,max_iter=LIMIT)
        assert ok==ok2 and it==it2 and np.array_equal(y,y2)
        checks.append(dict(r=r,alpha=a/100,index=0,max_prob_diff=float(abs(g-ref).max()),
                           errors=int((y!=x).sum()),iterations=int(it),identical=True))
    write('checks.csv',checks)


def main():
    assert protocol()==json.loads((ROOT/'protocol.json').read_text())
    with ProcessPoolExecutor(WORKERS,mp_context=get_context('spawn')) as pool:
        low=list(pool.map(trial,[(r,a,i,LIMIT) for r,a in LOW for i in range(COUNT)],chunksize=6))
        assert len(set(x['digest'] for x in low))==len(low)
        write('low_blocks.csv',low)
        for r,a in LOW:
            t=[b for b in low if (b['r'],b['alpha'])==(r,a/100)]
            print('low',r,a,sum(b['failed'] for b in t),'/',len(t),flush=True)
        long=list(pool.map(trial,[(r,a,i,400) for r,a in CELLS for i in (0,1)]))
        write('extended.csv',long)
        print('400 iterations',sum(b['failed'] for b in long),'/',len(long),flush=True)
    verify()
    print('NumPy LDPC checks passed',flush=True)


if __name__=='__main__':main()
