"""Separate response fitting and 97th-percentile threshold calibration."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import perf_counter
import json
from .models import *
from posterior_suite.run import save


def training_words(model,r,a,seed,count):
    rng=np.random.default_rng([seed,r,a])
    for _ in range(count):
        x=rng.integers(256,size=128)
        yield x,s.transmit(x,r,model[0],rng)


def calibrate(key):
    r,a=key
    model=design(r,a)
    recipes=model[3]
    b=recipes.mean(0)
    _,ridge,cuts=s.setup(a/100,r)
    cal=list(training_words(model,r,a,70311,48))
    ridge_scores=np.stack([ridge(y)[np.arange(128),x] for x,y in cal])
    assert float(np.quantile(ridge_scores,.97))==cuts['agp']
    result={'Ridge':dict(cut=float(cuts['agp']))}
    for method in METHODS[1:]:
        t=perf_counter()
        diagnostics=[]
        pairs=[(recipes[x]-b,estimate(y,model,method,diagnostics)-b)
               for x,y in training_words(model,r,a,845031,96)]
        # Empirical version of the local response and conditional variance
        # in ridge. Position-specific, fitted on a separate independent stream.
        truth,z=map(np.stack,zip(*pairs))
        gain=(truth*z).sum(axis=(0,2))/(truth**2).sum(axis=(0,2))
        variance=((z-gain[None,:,None]*truth)**2).mean(axis=(0,2))
        assert (gain>0).all() and (variance>0).all()
        params=dict(gain=gain.tolist(),variance=variance.tolist())
        score=scorer(model,method,params,diagnostics)
        d=np.stack([score(y) for x,y in cal])
        true=np.stack([row[np.arange(128),x] for row,(x,_) in zip(d,cal)])
        cut=float(np.quantile(true,.97))
        result[method]=dict(**params,cut=cut,train_k=float((d<=cut).sum(2).mean()),
                            max_gap=max(g for n,g in diagnostics),max_steps=max(n for n,g in diagnostics),
                            fit_seconds=perf_counter()-t)
        print(r,a,method,round(result[method]['train_k'],2),result[method]['max_steps'],
              result[method]['max_gap'],flush=True)
    save(ROOT/f'calibration_{r}_{a}.json',result)

if __name__=='__main__':
    with ProcessPoolExecutor(4,mp_context=get_context('spawn')) as pool:
        list(pool.map(calibrate,CELLS))
