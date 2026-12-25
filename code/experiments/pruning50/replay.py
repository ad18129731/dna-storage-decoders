"""Replay the Q97 to Q99.9 policy using only reads at the decoder interface."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from functools import lru_cache

from fig14_all import PAPER,TRIALS
from fig14_all.depth import sample,install,config,fast,s,np
from .run import ROOT,WORKERS,path


@lru_cache(None)
def retry_config(a):
    cp,dist,cuts=config(50,a)
    # Recalibrate independently of the experiment's threshold dictionary.
    rng=np.random.default_rng([70311,50,a])
    values=[]
    for _ in range(48):
        transmitted=rng.integers(256,size=128)
        observations=s.transmit(transmitted,50,cp,rng)
        values.append(dist(observations)[np.arange(128),transmitted])
    return cp,dist,dict(cuts,agp=float(np.quantile(np.stack(values),0.999)))


def decode50(code,words,a):
    """Opt-in 50-read D-AGP. Call depth.install() in an isolated worker first. a = 100 alpha."""
    if len(words)!=16 or any(len(w)!=50 for w in words):
        raise ValueError('Expected sixteen groups of fifty reads')
    original=config(50,a)
    relaxed=retry_config(a)
    feedback=None
    cache={}
    iterations=[]
    for rd in range(20):
        cfg=original if rd==0 else relaxed
        gamma,_,_,_=fast.inner(words,cfg,'agp',feedback,cache)
        guess,ok,n,ext=fast.decode(code,gamma,20)
        iterations.append(n)
        if ok or rd==19:break
        # Match the update in posterior_run.decode without calling the experimental driver.
        post=np.maximum(gamma,1.e-12)*ext
        post/=post.sum(1,keepdims=True)
        feedback=np.sqrt(post if feedback is None else feedback*post)
        feedback/=feedback.sum(1,keepdims=True)
    return guess,ok,iterations


def replay(key):
    r,a,i=key
    code,_,x,w=sample(*key)
    y,ok,it=decode50(code,w,a)
    errors=int((x!=y).sum())
    original=json.loads(path(key).read_text())
    h=original['paths']['Retry99.9']
    assert original['cuts']['Retry99.9']==[config(50,a)[2]['agp'],retry_config(a)[2]['agp']]
    assert it==[v['it'] for v in h]
    assert (errors,int(ok))==(h[-1]['errors'],h[-1]['ok'])
    return dict(alpha=f'{a/100:.2f}',index=i,rounds=len(it),iterations=sum(it),
                errors=errors,parity=int(ok),q97_errors=original['paths']['Q97'][-1]['errors'],
                dapp_errors=original['paths']['D-APP'][-1]['errors'])


def main():
    if not __debug__:raise RuntimeError('Enable assertions')
    keys=[(50,a,i) for i in range(TRIALS) for a in reversed(PAPER[50])]
    with ProcessPoolExecutor(max_workers=WORKERS,mp_context=get_context('spawn'),initializer=install) as pool:
        records=[]
        for j,b in enumerate(pool.map(replay,keys),1):
            records.append(b)
            if not j%200: print('Replay',j,'/',len(keys),flush=True)
    f=ROOT/'replay.csv'
    tmp=f.with_suffix('.tmp')
    with tmp.open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(f)
    print(len(records),'identical outcomes,',sum(b['errors']>0 for b in records),'failures.')


if __name__=='__main__':main()
