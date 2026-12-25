"""Held-out first-pass alignment check under receiver mismatch."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from dagp_mechanism.drift import transmit_with_path,word
from fig14_all.depth import config
from study import transmit
from .models import CELLS,PROFILES,METHODS,receiver
from .analyze import write

NWORDS=48
SEED=703994


def measure(key):
    r,a,i=key
    true=config(r,a)[0]
    rng=np.random.default_rng([SEED,r,a,i])
    symbols=rng.integers(256,size=128)
    state=rng.bit_generator.state
    reads,truth=transmit_with_path(symbols,r,true,rng)
    rng.bit_generator.state=state
    ordinary=transmit(symbols,r,true,rng)
    assert all(np.array_equal(x,y) for x,y in zip(reads,ordinary,strict=True))
    rows=[]
    for p in PROFILES:
        cfg=receiver(r,a,p)
        for m in METHODS:
            mode='Screened' if m=='D-AGP' else 'Full'
            val=word(reads,truth,symbols,cfg,mode)
            rows.append(dict(reads=r,alpha=a/100,index=i,method=m,profile=p,**val))
    return rows


def main():
    keys=[(r,a,i) for r,a in CELLS for i in range(NWORDS)]
    with ProcessPoolExecutor(4,mp_context=get_context('spawn')) as pool:
        rows=[d for group in pool.map(measure,keys,chunksize=6) for d in group]
    write('alignment_words.csv',rows)
    stats=[]
    rng=np.random.default_rng(7213841)
    for r,a in CELLS:
        draws=rng.integers(NWORDS,size=(10000,NWORDS))
        for m in METHODS:
            def values(p,k):
                data=[u for u in rows if u['reads']==r and u['method']==m and u['profile']==p]
                assert [v['index'] for v in data]==list(range(NWORDS))
                return np.array([v[k] for v in data])
            for p in PROFILES:
                row=dict(reads=r,alpha=a/100,method=m,profile=p,words=NWORDS,
                         boundaries=NWORDS*r*127)
                for k in ('drift_map_accuracy','drift_true_nll','drift_map_abs_error'):
                    vals=values(p,k)
                    change=vals-values('matched',k)
                    lo,hi=np.quantile(change[draws].mean(1),(.025,.975))
                    row[k]=vals.mean()
                    row[k+'_delta']=change.mean()
                    row[k+'_lo95']=lo
                    row[k+'_hi95']=hi
                stats.append(row)
                print(r,m,p,round(row['drift_map_accuracy'],5),round(row['drift_true_nll'],4))
    write('alignment.csv',stats)


if __name__=='__main__':main()
