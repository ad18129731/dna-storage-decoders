"""Reproducible, resumable matched experiments. Run from this directory."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse, hashlib, json, platform, sys
from pathlib import Path
from time import perf_counter as clock
import numpy as np
from scipy.special import logsumexp
from experiment import W41,N,channel_params,tables,transmit
from tune import statistics,scores,keep,neighborhood
from app_calc import app_calc
from ldpc_gf256 import make_ldpc,ldpc_encode,ldpc_check,ldpc_decode

PRIMARY = ['full','gd64','agp']
EXTRA = ['gd16','fixed128','agp1','agp5','zero_tail']
SCALES = (.5,.75,1.,1.25,1.5,2.)
GROUPS = {g:W41.reshape(-1,g,4).mean(0) for g in [16,64]}
ROOT = Path('data')

def setup(alpha,depth):
    cp = channel_params(1,alpha,N)
    weights = neighborhood(tables(cp),1.)
    recipes = W41@cp['p_sub'].T
    def distance(y):
        return scores(statistics(y,weights,recipes.mean(0)),recipes,4.,'density')
    # Independent training set for each channel. Never fit thresholds to evaluation words.
    rng = np.random.default_rng([70311,depth,round(100*alpha)])
    true_scores = []
    for _ in range(48):
        x = rng.integers(256,size=N)
        d = distance(transmit(x,depth,cp,rng))
        true_scores.extend(d[np.arange(N),x])
    cuts = dict(zip(['agp1','agp','agp5'],np.quantile(true_scores,[.99,.97,.95])))
    return cp,distance,cuts

def inner(words,model,mode,feedback=None,cache=None,minimum=1,expand=None):
    cp,distance,cuts = model
    t0 = clock()
    grouped = mode in ('gd16','gd64')
    sparse = mode in (*cuts,'zero_tail','fixed128')
    table = GROUPS[int(mode[2:])] if grouped else W41
    prior = np.full((len(words),N,len(table)),1/len(table))
    if feedback is not None:
        assert np.isfinite(feedback).all() and (feedback>0).all()
        # The four members of group g have indices g + 64*j.
        prior = feedback.reshape(-1,N,256//len(table),len(table)).sum(axis=2)
    if sparse:
        if cache is None:
            cache = {}
        for i,y in enumerate(words):
            if i not in cache:
                cache[i] = distance(y)
            d = cache[i]
            if feedback is not None:
                # Rerank using the current extrinsic information only.
                score = d - np.log(prior[i])
                d = score + logsumexp(-score,axis=1,keepdims=True)
            mask = keep(d,cuts['agp'])
            if minimum>1:
                best = np.argpartition(d,minimum-1,axis=1)[:,:minimum]
                np.put_along_axis(mask,best,True,axis=1)
            if expand is not None:
                mask |= expand[i,:,None] & keep(cache[i],cuts['agp'])
            # Restrict the LDPC prior. Geometry is used only for selection.
            p = prior[i]*mask if feedback is not None else mask
            prior[i] = p/p.sum(1,keepdims=True)
    t1 = clock()
    gamma = np.vstack([app_calc(y,table,p,cp['p_ins'],cp['p_del'],cp['Dmin'],
                                cp['Dmax'],cp['p_sub'],output_table=W41,
                                output_mask=p if sparse else None)
                       for y,p in zip(words,prior)])
    if sparse and mode!='zero_tail':
        omitted = prior.reshape(-1,256)==0
        count = omitted.sum(1,keepdims=True)
        gamma = np.where(omitted,.01/np.maximum(1,count),gamma*np.where(count,.99,1.))
    t2 = clock()
    assert np.all(gamma>=0) and np.allclose(gamma.sum(1),1)
    return gamma,prior.reshape(-1,len(table)),t1-t0,t2-t1

