"""Closed-form weighted regressions with post-fit clipping and normalization."""
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import numpy as np
from estimator_pilot.models import design, distance, CELLS, COUNT
ROOT=Path(__file__).resolve().parent
DIRECT=('Base GLS','Shared GLS')
METHODS=('Ridge','GLS',*DIRECT)
PENALTIES=(.5,1.,2.,4.,8.,16.)
N=128
normal=ct.CDLL(str(ROOT/'normal.so')).normal
normal.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int]+[ct.c_void_p]*4
normal.restype=ct.c_int


@lru_cache(None)
def compact(r,a):
    _,orig,_,recipes=design(r,a)
    width=max((x>0).sum(1).max() for x in orig.values())
    assert 1<=width<=32
    rows={}
    for length,A in orig.items():
        spans=np.empty((length,2),np.int32)
        weights=np.zeros((length,width))
        for j,row in enumerate(A):
            nz=np.flatnonzero(row)
            first,last=nz[0],nz[-1]+1
            spans[j]=(first,last-first)
            weights[j,:last-first]=row[first:last]
        rows[length]=(spans,weights,np.arange(length))
    return rows,recipes.mean(0),recipes


def equations(reads,model,method):
    rows,b,_=model
    hist={}
    for y in reads:
        length=len(y)
        if length not in hist: hist[length]=np.zeros((length,4))
        hist[length][rows[length][2],y]+=1
    ranges=np.vstack([rows[l][0] for l in hist])
    W=np.vstack([rows[l][1] for l in hist])
    counts=np.vstack(list(hist.values()))
    assert method in DIRECT
    k=4 if method==DIRECT[0] else 1
    G=np.zeros((k,N,N))
    B=np.empty((N,4))
    assert ranges.shape==(len(W),2) and counts.shape==(len(W),4)
    status=normal(len(W),k,ranges.ctypes.data,W.ctypes.data,W.shape[1],
                  counts.ctypes.data,b.ctypes.data,G.ctypes.data,B.ctypes.data)
    if status: raise ValueError(('invalid banded design',status))
    return G,B


def solve(G,B,b,penalty,raw=False):
    """Single multi-RHS solve or four base-specific solves, no optimizer."""
    mat=G.copy()
    mat.reshape(len(G),-1)[:,::N+1]+=penalty
    if len(G)==1:
        delta=np.linalg.solve(mat[0],B)
    else:
        delta=np.linalg.solve(mat,B.T[...,None])[...,0].T
    if raw:return delta
    p=np.maximum(b+delta,0.)
    total=p.sum(axis=1,keepdims=True)
    return np.divide(p,total,out=np.broadcast_to(b,p.shape).copy(),where=total>0)


def direct_scorer(model,method,params):
    _,b,recipes=model
    penalty=params['penalty']
    gain=np.array(params['gain'])
    variance=np.array(params['variance'])
    def score(reads):
        G,B=equations(reads,model,method)
        p=solve(G,B,b,penalty)
        return distance(p,recipes,gain,variance)
    return score
