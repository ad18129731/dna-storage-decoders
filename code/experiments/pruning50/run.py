"""Evaluate threshold variants independently on exactly the saved Figure 14 inputs."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from multiprocessing import get_context
from time import perf_counter as now
import hashlib, json, math

from . import ROOT, METHODS
from fig14_all import PAPER, TRIALS
from fig14_all import run as old
from fig14_all.depth import sample, config, install, code_for, fast, s, np
from posterior_suite.run import update, save

RAW=ROOT/'raw'
WORKERS=5
# A balanced Latin square for eight decoder variants.
OFFSETS=(0,1,7,2,6,3,5,4)


def setup_worker():
    install()
    code_for(0)
    code,cfg,x,w=sample(50,75,9999)
    for mode in ('full','agp'):
        g,_,_,_=fast.inner(w,cfg,mode)
        fast.decode(code,g,1)


@lru_cache(None)
def thresholds(r,a):
    cp,dist,cuts=config(r,a)
    # Reconstruct exactly the independent 48-word calibration set from study.setup.
    rng=np.random.default_rng([70311,r,a])
    scores=[]
    for _ in range(48):
        x=rng.integers(256,size=128)
        w=s.transmit(x,r,cp,rng)
        scores.extend(dist(w)[np.arange(128),x])
    c97,c99,c995,c999=map(float,np.quantile(scores,[.97,.99,.995,.999]))
    assert (c97,c99)==(cuts['agp'],cuts['agp1'])
    # Linear acts on the normalized probability cutoff, not on its negative log.
    c_linear=c97-math.log(r/100)
    return {'D-APP':(None,None),'Q97':(c97,c97),'Linear':(c_linear,c_linear),
            'Q99':(c99,c99),'Q99.5':(c995,c995),'Q99.9':(c999,c999),
            'First99.9':(c999,c97),'Retry99.9':(c97,c999)}


def decode(inputs,cuts):
    code,cfg,x,w=inputs
    mode='full' if cuts[0] is None else 'agp'
    params=[(cfg[0],cfg[1],{'agp':c}) for c in cuts]
    cache={}
    prior=None
    previous=None
    idx=np.arange(len(x))
    path=[]
    for rd in range(20):
        start=now()
        if rd:
            prior=update(g,ext,prior,True)
        inner=now()
        g,p,prep,app=fast.inner(w,params[int(rd>0)],mode,prior,cache)
        mid=now()
        y,ok,it,ext=fast.decode(code,g,20)
        stop=now()
        # All truth-based diagnostics are outside the timer and never affect the decoder.
        excluded=p[idx,x]==0
        err=y!=x
        k=(p>0).sum(1)
        nll=float(-np.log(np.maximum(g[idx,x],1e-12)).mean())
        row=dict(seconds=stop-start,feedback=inner-start,prep=prep,app=app,ldpc=stop-mid,
                 it=it,ok=int(ok),errors=int(err.sum()),inner_errors=int((g.argmax(1)!=x).sum()),
                 nll=nll,candidates=int(k.sum()),single=int((k==1).sum()),
                 excluded=int(excluded.sum()),both=int((excluded & err).sum()))
        if previous is not None:
            before,wrong=previous
            row.update(reentered=int((before & ~excluded).sum()),dropped=int((~before & excluded).sum()),
                       excluded_after_wrong=int((wrong & excluded).sum()),
                       wrong_again=int((wrong & err).sum()))
        path.append(row)
        previous=excluded,err
        if ok: break
    return path


def trial(key):
    r,a,i=key
    inputs=sample(*key)
    cuts=thresholds(r,a)
    shift=(i+PAPER[r].index(a))%8
    order=[METHODS[(shift+k)%8] for k in OFFSETS]
    paths={m:decode(inputs,cuts[m]) for m in order}
    return dict(r=r,a100=a,index=i,order=order,cuts=cuts,paths=paths)


def check_path(h):
    assert 1<=len(h)<=20
    for j,u in enumerate(h):
        assert u['ok'] in (0,1) and 1<=u['it']<=20
        assert (u['ok'] and j==len(h)-1) or (not u['ok'] and u['it']==20 and u['errors']>0)
        assert 0<=u['both']<=min(u['excluded'],u['errors'])<=2048 and max(u['excluded'],u['errors'])<=2048
        assert 0<u['seconds']<1e5 and 2048<=u['candidates']<=2048*256
        if j: assert h[j-1]['excluded']+u['dropped']-u['reentered']==u['excluded']
    assert h[-1]['ok'] or len(h)==20


def validate(key,d,methods=METHODS):
    r,a,i=key
    assert (d['r'],d['a100'],d['index'])==key
    assert d['order']==list(d['paths']) and set(d['order'])==set(methods)
    prior=json.loads(old.path(key).read_text())
    assert d['cuts']['Q97'][0]==prior['threshold']
    for m,h in d['paths'].items():
        check_path(h)
        if m in ('D-APP','Q97'):
            saved=prior['paths']['D-APP' if m=='D-APP' else 'D-AGP']
            assert [(u['errors'],u['it'],u['ok']) for u in h]==[(u['errors'],u['iterations'],u['parity']) for u in saved],(key,m)
    for m,v in [('Q97','Retry99.9'),('Q99.9','First99.9')]:
        if v in methods:
            for field in ('errors','ok','it','candidates','single','excluded','both','nll','inner_errors'):
                assert d['paths'][m][0][field]==d['paths'][v][0][field]


def protocol():
    sig=old.protocol()
    assert sig==json.loads((old.ROOT/'protocol_shallow.json').read_text())
    files=['pruning50/__init__.py','pruning50/run.py','fig14_all/blocks.csv']
    for f in files:
        sig['inputs'][f]=hashlib.sha256((ROOT.parent/f).read_bytes()).hexdigest()
    sig.update(r=50,scales=list(PAPER[50]),methods=list(METHODS),timing='independent',
               workers=WORKERS,calibration_prefix=70311,per_scale=TRIALS)
    return sig


def path(key,raw=RAW):
    return raw/('%d-%03d-%03d.json'%key)


def run(keys,sig,fn,raw=RAW,methods=METHODS):
    if not __debug__: raise RuntimeError('Enable verification')
    raw.mkdir(exist_ok=True)
    manifest=raw/'protocol.json'
    if manifest.exists():
        if sig!=json.loads(manifest.read_text()): raise RuntimeError('Protocol changed')
    else:
        assert not list(raw.glob('*.json'))
        save(manifest,sig)
    jobs=[]
    for key in keys:
        f=path(key,raw)
        if f.exists():validate(key,json.loads(f.read_text()),methods)
        else:jobs.append(key)
    if not jobs:
        print('All',len(keys),'saved blocks verified')
        return
    print('Starting',len(jobs),'matched blocks',len(methods),'arms',flush=True)
    start=now()
    with ProcessPoolExecutor(max_workers=WORKERS,mp_context=get_context('spawn'),initializer=setup_worker) as pool:
        active={pool.submit(fn,k):k for k in jobs}
        for n,f in enumerate(as_completed(active),1):
            d=f.result()
            key=active[f]
            validate(key,d,methods)
            save(path(key,raw),d)
            if n in (1,5,10) or n%25==0 or n==len(jobs):
                print(n,len(jobs),round(now()-start,1),'seconds',flush=True)
    save(ROOT/(raw.name+'-time-%d.json'%len(jobs)),dict(blocks=len(jobs),seconds=now()-start,workers=WORKERS))


if __name__=='__main__':
    run([(50,a,i) for i in range(TRIALS) for a in reversed(PAPER[50])],protocol(),trial)
