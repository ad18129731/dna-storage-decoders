"""Opt-in damped D-AGP decoder. Initialize the read-depth adapter in an isolated worker."""
from functools import lru_cache
import json

from fig14_all.depth import fast,pack,config,install
from posterior_suite.run import update
from . import ROOT
from .screen import cutoffs,pairs,name,DEPTHS,PAPER,RETRY


@lru_cache(None)
def selection(r):
    if r not in DEPTHS: raise ValueError('Expected 60, 70, 80, 90 or 100 reads')
    selected=json.loads((ROOT/'frozen.json').read_text())['winners'][str(r)]
    return next(p for p in pairs(r) if name(p)==selected)


@lru_cache(None)
def configs(r,a100,strategy='selected'):
    """Return (initial, retry) settings. Error scale a100 is integer 100 times alpha."""
    if r not in DEPTHS:raise ValueError('Expected 60, 70, 80, 90 or 100 reads')
    if strategy=='selected':p=selection(r)
    elif strategy=='retry':p=RETRY
    else:raise ValueError('Use selected or retry')
    if a100 not in PAPER[r]:raise ValueError('Expected an evaluated Figure 14 scale for this depth')
    cp,distance,old=config(r,a100)
    values=cutoffs(r,a100)
    return tuple((cp,distance,{**old,'agp':values[q]}) for q in p)


def decode(code,words,a100,*,strategy='selected'):
    """Decode with the selected policy, or use strategy='retry' for Q97 then Q99.9."""
    if fast.pack is not pack:raise RuntimeError('Call cutoff_depth.policy.install() in the worker first')
    if len(words)!=16 or any(len(w)!=len(words[0]) for w in words):
        raise ValueError('Expected 16 groups of equal depth')
    if len(words[0])==50 and strategy=='retry':
        from pruning50.replay import decode50
        return decode50(code,words,a100)
    first,retry=configs(len(words[0]),a100,strategy)
    prior=None
    cache={}
    iterations=[]
    for j in range(20):
        cfg=first if j==0 else retry
        gamma,_,_,_=fast.inner(words,cfg,'agp',prior,cache)
        y,ok,n,extrinsic=fast.decode(code,gamma,20)
        iterations.append(n)
        if ok or j==19:break
        prior=update(gamma,extrinsic,prior,True)
    return y,ok,iterations
