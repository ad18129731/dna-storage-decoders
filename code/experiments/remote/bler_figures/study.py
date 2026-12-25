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

def inner(words,model,mode,feedback=None):
    cp,distance,cuts = model
    t0 = clock()
    grouped = mode in ('gd16','gd64')
    sparse = mode in (*cuts,'zero_tail','fixed128')
    table = GROUPS[int(mode[2:])] if grouped else W41
    prior = np.full((len(words),N,len(table)),1/len(table))
    if feedback is not None:
        assert mode=='full'
        prior = feedback.reshape(-1,N,256)
    if sparse:
        for i,y in enumerate(words):
            d = distance(y)
            if mode=='fixed128':
                mask = np.zeros_like(d,dtype=bool)
                np.put_along_axis(mask,np.argpartition(d,127,axis=1)[:,:128],True,axis=1)
            else:
                mask = keep(d,cuts['agp' if mode=='zero_tail' else mode])
            prior[i] = mask/mask.sum(1,keepdims=True)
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

def quality(x,gamma,prior):
    active = prior>0
    miss = ~active[np.arange(len(x)),x%prior.shape[1]]
    k = active.sum(1)
    row = dict(raw_errors=int((x!=gamma.argmax(1)).sum()),excluded=int(miss.sum()),
               drift_k=k.mean(),output_k=k.mean() if prior.shape[1]==256 else 256,
               p10=np.percentile(k,10),p90=np.percentile(k,90))
    # Store a curve so the scale can be optimized across words, never per symbol.
    logp = np.log(np.maximum(gamma,1e-12))
    for s in SCALES:
        row[f'rate_{s}'] = 8 + (s*logp[np.arange(len(x)),x]-logsumexp(s*logp,axis=1)).mean()/np.log(2)
    return row,miss

def decode(words,x,model,mode,code):
    feedback = None
    history = []
    for i in range(4 if code else 1):
        gamma,prior,prep,app = inner(words,model,mode if not i else 'full',feedback)
        if not i:
            row,miss = quality(x,gamma,prior)
        if code is None:
            return dict(row,prep_s=prep,app_s=app,total_s=prep+app)
        t = clock()
        guess,ok,it,feedback = ldpc_decode(code,gamma,max_iter=20)
        elapsed = clock()-t
        assert ok==ldpc_check(code,guess)
        wrong = guess!=x
        history.append(dict(prep_s=prep,app_s=app,ldpc_s=elapsed,iterations=int(it),
                            errors=int(wrong.sum()),parity=bool(ok)))
        if not i:
            row['recovered'] = int((miss & ~wrong).sum())
            if mode!='full':
                feedback = None  # uniform full restart after a failed approximation
        if ok:
            break
    for key in ('prep_s','app_s','ldpc_s','iterations'):
        row[key] = sum(h[key] for h in history)
    return dict(row,total_s=row['prep_s']+row['app_s']+row['ldpc_s'],rounds=len(history),
                first_errors=history[0]['errors'],final_errors=history[-1]['errors'],
                failed=int(wrong.any()),history=history)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['pilot','screen','ablate','coded'])
    parser.add_argument('--alphas',nargs='+',type=float)
    parser.add_argument('--depths',nargs='+',type=int)
    parser.add_argument('--count',type=int,help='Total independent units per cell, including finished units')
    args = parser.parse_args()
    stage = args.stage
    coded = stage in ('pilot','coded')
    methods = PRIMARY+EXTRA if stage=='ablate' else PRIMARY
    count = args.count or dict(pilot=3,screen=12,ablate=8,coded=30)[stage]
    alphas = args.alphas or ([.8,1.] if stage in ('pilot','ablate') else [.8,.9,1.,1.05,1.1,1.2])
    depths = args.depths or ([50,100,150] if stage=='screen' else [100])
    code = make_ldpc(2048,768,dv=2,seed=1,cache_dir='cache') if coded else None
    if coded:
        ldpc_decode(code,np.eye(256)[np.zeros(2048,dtype=int)],max_iter=1)
    source = hashlib.sha256(b''.join(Path(f+'.py').read_bytes() for f in
            ['study','experiment','app_calc','ldpc_gf256','channel_sim','composite_alphabet','tune'])).hexdigest()
    for depth in depths:
        for alpha in alphas:
            a = round(alpha*100)
            assert abs(a/100-alpha)<1e-9 and 0<alpha<=2 and depth>0
            folder = ROOT/stage/f'r{depth}_a{a}'
            folder.mkdir(exist_ok=True,parents=True)
            model = setup(alpha,depth)
            manifest = dict(source=source,python=sys.version,numpy=np.__version__,host=platform.platform(),
                            thresholds=model[2],methods=methods,depth=depth,alpha=alpha)
            meta = folder/'manifest.json'
            if meta.exists() and json.loads(meta.read_text())!=manifest:
                raise RuntimeError(f'Incompatible study metadata in {folder}')
            meta.write_text(json.dumps(manifest,indent=2))
            warm = np.random.default_rng(922)
            y = transmit(warm.integers(256,size=N),depth,model[0],warm)
            for m in methods:
                inner([y],model,m)
            for i in range(count):
                path = folder/f'{i:06}.json'
                if path.exists():
                    continue
                seed = [871234,['pilot','screen','ablate','coded'].index(stage),depth,a,i]
                rng = np.random.default_rng(seed)
                x = ldpc_encode(code,rng.integers(256,size=code['K'])) if coded else rng.integers(256,size=N)
                assert not coded or ldpc_check(code,x)
                words = [transmit(row,depth,model[0],rng) for row in x.reshape(-1,N)]
                offset = (a+i)%len(methods)
                results = []
                for order,m in enumerate(methods[offset:]+methods[:offset]):
                    result = decode(words,x,model,m,code)
                    results.append(dict(stage=stage,depth=depth,alpha=alpha,unit=i,seed=seed,
                                        order=order,method=m,n=len(x),**result))
                tmp = path.with_suffix('.tmp')
                tmp.write_text(json.dumps(results,allow_nan=False))
                tmp.replace(path)
                print(folder,i,[(r['method'],round(r['total_s'],2),r.get('failed')) for r in results],flush=True)

if __name__=='__main__':
    main()
