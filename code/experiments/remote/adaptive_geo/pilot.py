"""Run with OPENBLAS_NUM_THREADS=1 python -B pilot.py"""
import csv
from time import perf_counter as clock
import numpy as np
from experiment import N, W41, transmit, tables, channel_params
from ldpc_gf256 import make_ldpc, ldpc_encode, ldpc_check, ldpc_decode
from app_calc import app_calc

def shortlist(reads, lookup, recipes, k):
    # Each length group shares the same expected mixing matrix.
    hist = {}
    for y in reads:
        if len(y) not in hist:
            hist[len(y)] = np.zeros((len(y),4))
        hist[len(y)][np.arange(len(y)),y] += 1
    gram = np.zeros((N,N))
    rhs = np.zeros((N,4))
    background = recipes.mean(0)
    for length, counts in hist.items():
        w = lookup[length][2]
        depth = counts[0].sum()
        gram += depth * (w @ w.T)
        rhs += w @ (counts-depth*background)
    p = np.maximum(0,background + np.linalg.solve(gram+2*np.eye(N),rhs))
    p /= p.sum(1,keepdims=True)
    distance = (recipes**2).sum(1) - 2*p@recipes.T
    idx = np.argpartition(distance,k-1,axis=1)[:,:k]
    mask = np.zeros_like(distance)
    np.put_along_axis(mask,idx,1/k,axis=1)
    return mask

def attempt(words, cp, lookup, mode, k, prior=None):
    start = clock()
    if mode == 'full':
        if prior is None:
            prior = np.full((2048,256),1/256)
    else:
        recipes = W41 @ cp['p_sub'].T
        prior = np.vstack([shortlist(y,lookup,recipes,k) for y in words])
    t = clock()
    gamma = np.vstack([app_calc(y,W41,p,cp['p_ins'],cp['p_del'],cp['Dmin'],
                              cp['Dmax'],cp['p_sub'],restrict_output=mode=='list')
                       for y,p in zip(words,prior.reshape(-1,N,256))])
    if mode == 'list':
        # Reserve 1% mass for the tail so LDPC can reverse a shortlist mistake.
        gamma *= .99
        gamma[prior==0] = .01/(256-k)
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
    first = [outside.sum(),raw.sum(),wrong.sum(),(outside & ~wrong).sum(),it,times.sum()]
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
    conditions = [(.8,128),(1.,128),(.5,64),(.2,32)]
    configs = {a:channel_params(1,a,N) for a,k in conditions}
    lookups = {a:tables(cp) for a,cp in configs.items()}
    ldpc_decode(code,np.eye(256)[np.zeros(2048,dtype=int)],max_iter=1)
    with open('blocks.csv','w') as f:
        writer = csv.writer(f)
        writer.writerow('alpha seed mode k excluded raw_errors first_errors recovered_excluded first_iters first_s rounds iterations final_errors prep_s app_s ldpc_s total_s'.split())
        for block in range(3):
            for j,(alpha,k) in enumerate(conditions):
                seed = 881000+block*10+j
                rng = np.random.default_rng(seed)
                cp = configs[alpha]
                sent = ldpc_encode(code,rng.integers(256,size=code['K']))
                assert ldpc_check(code,sent)
                words = [transmit(row,100,cp,rng) for row in sent.reshape(-1,N)]
                methods = [('full',256),('list',k),('restore',32)]
                offset = (block+j)%3
                for mode,size in methods[offset:]+methods[:offset]:
                    row = [alpha,seed,mode,size]+measure(words,cp,lookups[alpha],mode,size,sent)
                    writer.writerow(row)
                    f.flush()
                    print(*row,flush=True)
