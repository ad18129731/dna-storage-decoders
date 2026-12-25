"""Figure 10 gross-scale check, pooling positions (not the position-wise estimator)."""
from pathlib import Path
import csv
from multiprocessing import get_context
import numpy as np,study as s, fast
from channel_sim import channel_params
def job(key):
    a,i=key
    cp=channel_params(1,a/100,128)
    rng=np.random.default_rng([790622,a,i])
    x=rng.integers(256,size=(16,128))
    w=[s.transmit(y,100,cp,rng) for y in x]
    g,*_=fast.inner(w,(cp,None,None),'full')
    return np.bincount(256*x.ravel()+g.argmax(1),minlength=65536).reshape(256,256)
def score(n):
    p=n/n.sum()
    row=p.sum(1,keepdims=True)
    col=p.sum(0,keepdims=True)
    j=p>0
    return np.sum(p[j]*np.log2(p[j]/(row*col)[j]))
if __name__=='__main__':
    with get_context('spawn').Pool(4) as pool,Path(__file__).with_name('mi.csv').open('w') as f:
        w=csv.writer(f);w.writerow('alpha words symbol_pairs pooled_mi_first_half pooled_mi_all paper_fig10_approx'.split())
        for a,offset in [(100,15.810),(110,20.894),(120,29.078)]:
            n=list(pool.imap(job,[(a,i) for i in range(128)]))
            result=[a/100,2048,262144,score(sum(n[:64])),score(sum(n)),(700.9334-offset-584.7144)*7/121.613]
            w.writerow(result);f.flush();print(result,flush=True)
