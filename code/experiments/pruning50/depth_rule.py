"""Continuous read-depth rule. Only calibration words or the read depth determine a cutoff."""
from functools import lru_cache
from .run import config, np, s, thresholds


def percentile(r):
    # Loosen the screen below 100 reads, reaching the 99.9th percentile at r=50.
    return .97 + .029 * max(0.,min(1.,(100.-r)/50.))


@lru_cache(None)
def adaptive_cut(r,a):
    if r>=100: return thresholds(r,a)['Q97'][0]
    if r<=50: return thresholds(r,a)['Q99.9'][0]
    cp,dist,_=config(r,a)
    rng=np.random.default_rng([70311,r,a])
    scores=[]
    for _ in range(48):
        x=rng.integers(256,size=128)
        d=dist(s.transmit(x,r,cp,rng))
        scores.extend(d[np.arange(128),x])
    return float(np.quantile(scores,percentile(r)))


def adaptive_config(r,a):
    """Return a study.setup-compatible configuration. a is the integer 100 times alpha."""
    cp,dist,old=config(r,a)
    return cp,dist,{**old,'agp':adaptive_cut(r,a)}
