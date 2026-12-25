"""Pooled multinomial likelihood and covariance-weighted least squares."""
import ctypes as ct
from pathlib import Path
from functools import lru_cache
import numpy as np

import study as s
from tune import neighborhood

ROOT=Path(__file__).resolve().parent
METHODS=('Ridge','ML','GLS')
CELLS=((50,85),(50,95),(100,120),(100,135))
COUNT=24
TOL=2e-5
LIMIT=3000
fit=ct.CDLL(str(ROOT/'fit.so')).fit
fit.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*6+[ct.c_int,ct.c_double]
fit.restype=ct.c_int


@lru_cache(None)
def design(r,a):
    cp=s.channel_params(1,a/100,128)
    W=neighborhood(s.tables(cp),1.)
    origins={length:np.ascontiguousarray(w.T) for length,w in W.items()}
    sub=np.ascontiguousarray(cp['p_sub'].T)
    recipes=s.W41@sub
    return cp,origins,sub,recipes


def counts_by_length(reads,origins):
    hist={}
    for y in reads:
        length=len(y)
        if length not in hist:
            hist[length]=np.zeros((length,4))
        hist[length][np.arange(length),y]+=1
    return np.vstack([origins[l] for l in hist]),np.vstack(list(hist.values()))


def inputs(reads,model,method):
    cp,origins,sub,recipes=model
    A,C=counts_by_length(reads,origins)
    # One pooled pilot vote per input at the alphabet mean keeps all variances
    # positive, even in groups with a single observed read. No ridge fit.
    if method=='GLS':
        votes=A.T@C+recipes.mean(0)
        pilot=A@(votes/votes.sum(1,keepdims=True))
    else:
        pilot=np.empty_like(C)  # unused for ML
    return A,C,sub,pilot


def solve(args,method,tol=TOL,limit=LIMIT):
    A,C,sub,pilot=args
    assert A.shape==(len(C),128) and C.shape==pilot.shape==(len(A),4) and sub.shape==(4,4)
    q=np.empty((128,4))
    stats=np.empty(3)
    arrays=(A,C,sub,pilot,q,stats)
    assert all(t.flags.c_contiguous and t.dtype==np.float64 for t in arrays)
    assert method in ('ML','GLS')
    n=fit(len(A),int(method=='ML'),*(t.ctypes.data for t in arrays),limit,tol)
    if (n<1 or not np.isfinite(stats).all() or stats[1]>stats[0]+1e-8 or
        q.min() < -1e-10 or not np.all(abs(q.sum(1)-1)<1e-8)):
        raise RuntimeError((method,n,stats,q.min(),q.max()))
    return q,n,stats


def estimate(reads,model,method,diagnostics=None):
    args=inputs(reads,model,method)
    q,n,stats=solve(args,method)
    if diagnostics is not None: diagnostics.append((n,float(stats[2])))
    return q@model[2]


def distance(p,recipes,gain,variance):
    """All methods use gain-corrected negative log normalized recipe weights."""
    b=recipes.mean(0)
    x=recipes-b
    z=p-b
    h=np.asarray(gain)[:,None]
    cost=((z*z).sum(1,keepdims=True)+h*h*(x*x).sum(1)-2*h*(z@x.T))
    cost/=2*np.asarray(variance)[:,None]
    cost-=cost.min(1,keepdims=True)
    return cost+np.log(np.exp(-cost).sum(1,keepdims=True))


def scorer(model,method,params,diagnostics):
    def score(reads):
        p=estimate(reads,model,method,diagnostics)
        return distance(p,model[3],params['gain'],params['variance'])
    return score
