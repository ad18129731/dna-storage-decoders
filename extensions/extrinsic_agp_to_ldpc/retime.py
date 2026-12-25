"""Interleave both feedback rules on the same ridge blocks to compare elapsed time."""
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import numpy as np
from damped_agp_to_ldpc.decoder import decode as posterior_decode
from .decoder import decode as extrinsic_decode
from .run import (sample, WORKERS, ROUNDS, ITERS, MAIN, first, posterior, path,
                  monitor, validate, ROOT, protocol)
from .analyze import write


def warm():
    for r,a in MAIN:
        code,cfg,_,words=sample(r,a,9999)
        for fn in (posterior_decode,extrinsic_decode):
            fn(code,words,cfg[1],max_rounds=2,max_iterations=1)


def run_pair(key):
    code,cfg,x,words=sample(*key)
    ex=json.loads(path(key).read_text())
    validate(key,ex)
    po=json.loads(posterior.path(key).read_text())
    assert first.old.fingerprint(x,words)==ex['digest']==po['digest']
    methods=[('posterior',posterior_decode,po),('extrinsic',extrinsic_decode,ex)]
    # Every condition uses two of each order and each wave balances both orders.
    if (MAIN.index(key[:2])+key[2])%2:methods.reverse()
    results=dict(r=key[0],alpha=key[1]/100,index=key[2],first=methods[0][0])
    for name,fn,old in methods:
        history=[]
        fn(code,words,cfg[1],ROUNDS,ITERS,monitor(x,history))
        for a,b in zip(history,old['methods']['Ridge'],strict=True):
            for k in ('step','errors','iterations','parity','before','mean_maxprob','logloss_bits'):
                assert abs(a[k]-b[k])<1e-10
        for stage in ('prep_s','ldpc_s','total_s'):
            results[name+'_'+stage]=sum(u[stage] for u in history)
        results[name+'_feedback_s']=sum(u['prep_s'] for u in history[1:])
    return results


def main():
    assert protocol()==json.loads((ROOT/'protocol.json').read_text())
    keys=[(r,a,i) for i in range(4) for r,a in MAIN]
    with ProcessPoolExecutor(WORKERS,mp_context=get_context('spawn'),initializer=warm) as pool:
        rows=list(pool.map(run_pair,keys))
    write('retimed_ridge.csv',rows)
    rng=np.random.default_rng(145224)
    # One draw per pair, stratified by condition and which schedule ran first.
    groups=[[j for j,x in enumerate(rows) if (x['r'],round(100*x['alpha']))==key and x['first']==first]
            for key in MAIN for first in ('posterior','extrinsic')]
    assert all(len(g)==2 for g in groups)
    picks=np.hstack([rng.choice(g,(10000,2)) for g in groups])
    out=[]
    for stage in ['total_s','feedback_s','ldpc_s']:
        p,e=[np.array([d[k+'_'+stage] for d in rows]) for k in ('posterior','extrinsic')]
        lo,hi=np.quantile(e[picks].sum(1)/p[picks].sum(1),[.025,.975])
        out.append(dict(stage=stage,blocks=len(p),posterior_s=float(p.sum()),extrinsic_s=float(e.sum()),
                        ratio=float(e.sum()/p.sum()),lower95=float(lo),upper95=float(hi),
                        faster=int(sum(e<p))))
        print(out[-1])
    write('retiming.csv',out)


if __name__=='__main__':main()
