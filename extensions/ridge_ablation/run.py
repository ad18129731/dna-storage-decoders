"""Paired weighted-count versus ridge D-AGP ablation."""
import os
for key in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import csv
from time import perf_counter
from multiprocessing import get_context
import numpy as np
import study, fast
from tune import statistics, scores, neighborhood, keep
from experiment import N,W41,tables,transmit
from channel_sim import channel_params

ALPHAS=(105,110,115,120)
METHODS=("Ridge","Weighted counts","Corrected weighted counts")
ROOT=Path(__file__).resolve().parent

def setup(a):
    cp=channel_params(1,a/100,N)
    weights=neighborhood(tables(cp),1.)
    recipes=W41@cp["p_sub"].T
    b=recipes.mean(0)
    x=recipes-b
    variance=recipes.var(0).mean()
    # The row totals of W and the sum of each Gram row coincide.
    row_mass={L:w.sum(1) for L,w in weights.items()}
    grams={L:w@w.T for L,w in weights.items()}
    def hist(reads):
        groups={}
        for y in reads:
            if len(y) not in groups: groups[len(y)]=np.zeros((len(y),4))
            groups[len(y)][np.arange(len(y)),y]+=1
        return groups
    def weighted(reads,corrected=False):
        groups=hist(reads)
        numerator=np.zeros((N,4))
        denom=np.zeros(N)
        if corrected: g=np.zeros((N,N))
        for L,c in groups.items():
            r=c[0].sum()
            numerator+=weights[L]@c
            denom+=r*row_mass[L]
            if corrected:g+=r*grams[L]
        p=numerator/denom[:,None]
        if corrected:
            H=g/denom[:,None]
            h=H.diagonal()[:,None]
            # Under the same ridge Gaussian surrogate, this accounts
            # for cross-position interference and approximate count noise.
            var=variance*((H**2).sum(1,keepdims=True)-h*h+4*h/denom[:,None])
            delta=p-b
        else:
            # Simple Euclidean distance; effective variance corresponds
            # to the sampling uncertainty of an aligned count estimate.
            h=np.ones((N,1))
            var=np.full((N,1),variance)
            delta=p-b
        d=((delta**2).sum(1,keepdims=True)+h*h*(x*x).sum(1)-2*h*(delta@x.T))/(2*var)
        d-=d.min(1,keepdims=True)
        return d+np.log(np.exp(-d).sum(1,keepdims=True))
    return cp,[
        lambda reads:scores(statistics(reads,weights,b),recipes,4.,'density'),
        lambda reads:weighted(reads),
        lambda reads:weighted(reads,True)
    ]

def calibrate(a,cp,methods):
    rng=np.random.default_rng([70311,100,a])
    vals=[[] for _ in methods]
    for i in range(48):
        x=rng.integers(256,size=N); w=transmit(x,100,cp,rng)
        for m,fun in enumerate(methods):
            vals[m].extend(fun(w)[np.arange(N),x])
    return [float(np.quantile(v,.97)) for v in vals]

def screen():
    path=ROOT/'screen.csv'
    with path.open('w') as f:
        out=csv.writer(f)
        out.writerow(['alpha','word','method','seconds','cutoff','kept','correct_kept','top1','top16','top64','rank_sum'])
        for a in ALPHAS:
            cp,methods=setup(a); cuts=calibrate(a,cp,methods)
            for i in range(200):
                rng=np.random.default_rng([441754,a,i])
                x=rng.integers(256,size=N); w=transmit(x,100,cp,rng)
                for m in [(j+i)%3 for j in range(3)]:
                    t=perf_counter();d=methods[m](w);elapsed=perf_counter()-t
                    mask=keep(d,cuts[m]);rank=(d<d[np.arange(N),x,None]).sum(1)+1
                    out.writerow([a,i,METHODS[m],elapsed,cuts[m],mask.sum(),mask[np.arange(N),x].sum(),(rank<=1).sum(),(rank<=16).sum(),(rank<=64).sum(),rank.sum()])
            f.flush()
            print('screen completed',a,flush=True)

def init():
    global CODE,MODELS
    CODE=study.make_ldpc(2048,768,2,seed=0,cache_dir='cache')
    MODELS={}
    for a in ALPHAS:
        cp,methods=setup(a)
        cuts=calibrate(a,cp,methods)
        MODELS[a]=[(cp,method,{'agp':cut}) for method,cut in zip(methods,cuts)]

def decode(a,i,m,x,w):
    fb=None;cache={};iters=0;start=perf_counter()
    for rd in range(1,21):
        g,p,_,_=fast.inner(w,MODELS[a][m],'agp',fb,cache)
        if rd==1:first=(int((p>0).sum()),int((p[np.arange(len(x)),x]>0).sum()))
        guess,ok,it,ext=fast.decode(CODE,g,20);iters+=it
        if ok or rd==20:break
        post=np.maximum(g,1e-12)*ext;post/=post.sum(1,keepdims=True)
        fb=np.sqrt(post if fb is None else fb*post);fb/=fb.sum(1,keepdims=True)
    return [a,i,METHODS[m],perf_counter()-start,rd,iters,int((guess!=x).sum()),int(ok),*first]

def job(pair):
    a,i=pair
    rng=np.random.default_rng([481203,a,i])
    x=study.ldpc_encode(CODE,rng.integers(256,size=1280))
    w=[transmit(row,100,MODELS[a][0][0],rng) for row in x.reshape(-1,128)]
    return [decode(a,i,(i+j)%3,x,w) for j in range(3)]

def blocks():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('mode');parser.add_argument('--blocks',type=int,default=20)
    args=parser.parse_args()
    jobs=[(a,i) for i in range(args.blocks) for a in reversed(ALPHAS)]
    with (ROOT/'blocks.csv').open('w') as f,get_context('spawn').Pool(5,initializer=init) as pool:
        out=csv.writer(f)
        out.writerow(['alpha','block','method','seconds','rounds','iterations','errors','syndrome_zero','first_kept','first_correct_kept'])
        for j,rows in enumerate(pool.imap_unordered(job,jobs),1):
            out.writerows(rows);f.flush()
            if j%8==0:print('blocks completed',j,'/',len(jobs),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='screen':screen()
    else:blocks()
