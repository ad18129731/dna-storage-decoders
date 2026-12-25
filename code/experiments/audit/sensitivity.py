"""Replay the cross-platform discrepancy under controlled local perturbations."""
import numpy as np, csv, ctypes as ct
from multiprocessing import get_context
from pathlib import Path
import study as s,fast
root=Path(__file__).parent
def run(variant):
    code=s.make_ldpc(2048,768,2,1,'cache')
    rng=np.random.default_rng([7160453,125,5])
    x=s.ldpc_encode(code,rng.integers(256,size=1280))
    cfg=s.setup(1.25,100)
    words=[s.transmit(row,100,cfg[0],rng) for row in x.reshape(-1,128)]
    orig=fast.lib
    if variant=='fma':
        lib=ct.CDLL(str(root.resolve()/'fma.so'))
        for n in ['app','ldpc']:
            getattr(lib,n).argtypes=getattr(orig,n).argtypes
            getattr(lib,n).restype=getattr(orig,n).restype
        fast.lib=lib
    fb=None
    result=[]
    saved=[]
    for rd in range(1,21):
        g,*_=fast.inner(words,cfg,'full',fb)
        if rd==1:
            if variant in ['ulp_up','ulp_down']:
                g=np.nextafter(g,np.inf if variant=='ulp_up' else 0.)
            start=g.copy()
        y,ok,it,e=fast.decode(code,g)
        if rd==1:initial=e.copy()
        result.append([variant,rd,it,int((y!=x).sum()),int(ok)])
        if ok:break
        fb=np.sqrt(e if fb is None else fb*e)
        fb/=fb.sum(1,keepdims=True)
    fast.lib=orig
    return result,start,initial
if __name__=='__main__':
    with get_context('spawn').Pool(4) as pool, (root/'sensitivity.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow('variant round iterations errors parity'.split())
        for h,g,e in pool.imap(run,['native','ulp_up','ulp_down','fma']):
            if h[0][0]=='native':g0,e0=g,e
            print(h[0][0],'initial APP and feedback deltas',abs(g-g0).max(),abs(e-e0).max(), 'errors', [r[3] for r in h],flush=True)
            w.writerows(h)
