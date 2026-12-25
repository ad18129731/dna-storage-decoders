"""Isolated worker initialization and read-depth dependent calibration."""
import ctypes as ct
from functools import lru_cache
from . import ROOT
from fig14_all import DEPTHS,depth
from fig14_all.depth import sample,config,fast,s,np
from pruning50.run import decode,check_path,save

legacy=depth.kernel


@lru_cache(None)
def kernel(r):
    if r in DEPTHS:return legacy(r)
    if not 30<=r<=200:raise ValueError(r)
    lib=ct.CDLL(str(ROOT/f'kernels{r}.so'))
    lib.app_depth.argtypes=[]
    lib.app_depth.restype=ct.c_int
    if lib.app_depth()!=r:raise ValueError('APP read depth mismatch')
    lib.app.argtypes=fast.lib.app.argtypes
    lib.app.restype=None
    return lib.app


def install():
    depth.DEPTHS=tuple(range(30,201))
    depth.kernel=kernel
    depth.install()
    depth.code_for(0)


@lru_cache(None)
def scores(r,a):
    cp,dist,cuts=config(r,a)
    rng=np.random.default_rng([70311,r,a])
    true=[]
    for _ in range(48):
        x=rng.integers(256,size=128)
        true.extend(dist(s.transmit(x,r,cp,rng))[np.arange(128),x])
    result=np.asarray(true)
    assert np.isfinite(result).all() and np.quantile(result,.97)==cuts['agp']
    return result


@lru_cache(None)
def cutoff(r,a,q):
    if not 0<q<100:raise ValueError(q)
    return float(np.quantile(scores(r,a),q/100))
