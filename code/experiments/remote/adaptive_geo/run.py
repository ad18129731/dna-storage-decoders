"""Run with OPENBLAS_NUM_THREADS=1 python -B run.py"""
import csv
from time import perf_counter as clock
import numpy as np
from experiment import N, W41, transmit, tables, channel_params
from ldpc_gf256 import make_ldpc, ldpc_encode, ldpc_check, ldpc_decode
from app_calc import app_calc

from pilot import shortlist
import pandas as pd
from tune import neighborhood, statistics, scores, keep

def adaptive(y, config, recipes):
    weights, params = config
    stats = statistics(y,weights,recipes.mean(0))
    d = scores(stats,recipes,params.ridge,params.kind)
    mask = keep(d,params.threshold)
    return mask/mask.sum(1,keepdims=True)

def attempt(words, cp, lookup, mode, k, prior=None):
    start = clock()
    if mode == 'full':
        if prior is None:
            prior = np.full((2048,256),1/256)
    else:
        recipes = W41 @ cp['p_sub'].T
        if mode=='adaptive':
            prior = np.vstack([adaptive(y,lookup,recipes) for y in words])
        else:
            prior = np.vstack([shortlist(y,lookup,recipes,k) for y in words])
    t = clock()
    gamma = np.vstack([app_calc(y,W41,p,cp['p_ins'],cp['p_del'],cp['Dmin'],
                              cp['Dmax'],cp['p_sub'],restrict_output=mode!='full')
                       for y,p in zip(words,prior.reshape(-1,N,256))])
    if mode != 'full':
        # Reserve 1% mass for the tail so LDPC can reverse a shortlist mistake.
        omitted = (prior==0).sum(1,keepdims=True)
        gamma = np.where(prior==0,.01/np.maximum(omitted,1),gamma*np.where(omitted,.99,1.))
        assert np.allclose((gamma*(prior==0)).sum(1), .01*(omitted[:,0]>0))
    u = clock()
    guess, ok, it, ext = ldpc_decode(code,gamma,max_iter=20)
    end = clock()
    assert np.isfinite(gamma).all() and np.allclose(gamma.sum(1),1)
    assert ok == ldpc_check(code,guess)
    return prior,gamma,guess,ok,it,ext,np.array([t-start,u-t,end-u])

def measure(words,cp,lookup,mode,k,sent):
    prior,gamma,guess,ok,it,ext,times = attempt(words,cp,lookup,mode,k)
    outside = prior[np.arange(len(sent)),sent]==0
    raw = gamma.argmax(1)!=sent
    wrong = guess!=sent
    sizes = (prior>0).sum(1)
    first = [sizes.mean(),*np.percentile(sizes,[10,90]),outside.sum(),raw.sum(),wrong.sum(),(outside & ~wrong).sum(),it,times.sum()]
    # Restart from uniform with the full decoder on syndrome failure, then allow feedback.
    rounds = 1
    ext = None if mode!='full' else ext
    while not ok and rounds<4:
        _,_,guess,ok,steps,ext,elapsed = attempt(words,cp,lookup,'full',256,ext)
        times += elapsed
        rounds += 1
        it += steps
    return first+[rounds,it,(guess!=sent).sum(),*times,times.sum()]

if __name__=='__main__':
    code = make_ldpc(2048,768,dv=2,seed=1,cache_dir='cache')
    params = list(pd.read_csv('chosen.csv').itertuples())
    configs = {p.alpha:channel_params(1,p.alpha,N) for p in params}
    lookups = {a:tables(cp) for a,cp in configs.items()}
    ldpc_decode(code,np.eye(256)[np.zeros(2048,dtype=int)],max_iter=1)
    with open('blocks.csv','w') as f:
        writer = csv.writer(f)
        writer.writerow('alpha seed mode mean_k p10 p90 excluded raw_errors first_errors recovered_excluded first_iters first_s rounds iterations final_errors prep_s app_s ldpc_s total_s'.split())
        for block in range(3):
            for j,p in enumerate(params):
                seed = 932000+block*10+j
                rng = np.random.default_rng(seed)
                cp = configs[p.alpha]
                lookup = lookups[p.alpha]
                config = neighborhood(lookup,p.power),p
                sent = ldpc_encode(code,rng.integers(256,size=code['K']))
                assert ldpc_check(code,sent)
                words = [transmit(row,100,cp,rng) for row in sent.reshape(-1,N)]
                methods = [('full',lookup),('fixed',lookup),('adaptive',config)]
                offset = (block+j)%3
                for mode,table in methods[offset:]+methods[:offset]:
                    row = [p.alpha,seed,mode]+measure(words,cp,table,mode,128,sent)
                    writer.writerow(row)
                    f.flush()
                    print(*row[:4], 'rounds/iters/errors',*row[12:15],row[-1],flush=True)
