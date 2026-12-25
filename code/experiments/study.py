"""Reproducible, resumable matched experiments. Run from this directory."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse, hashlib, json, platform, sys
from pathlib import Path
from time import perf_counter as clock
import numpy as np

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


