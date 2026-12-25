"""Screen candidate cutoff pairs on a stratified subset of the Figure 14 grid."""
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
from multiprocessing import get_context
from time import perf_counter as now

from . import ROOT
from fig14_all import PAPER
from pruning50 import run as base
from pruning50.depth_check import original,signature
from pruning50.depth_rule import percentile
from fig14_all.depth import config,sample,s,fast,np
from posterior_suite.run import update,save

DEPTHS=(60,70,80,90,100)
GRID=tuple((r,a) for r in DEPTHS for a in PAPER[r])
N=12
RAW=ROOT/'search'
WORKERS=5
# Percentiles are stored as integer tenths of a percent.
FIXED=(950,970,980,990,995,999)
DEFAULT=(970,970)
RETRY=(970,999)
LOOSE=(999,999)


def pairs(r):
    p=[(q,q) for q in FIXED]+[(q,999) for q in FIXED[:-1]]+[(970,990),(980,990),(990,970)]
    if r<100:
        q=round(1000*percentile(r),1)
        p.extend([(q,q),(q,999)])
    assert len(set(p))==len(p)
    return p


def name(p):
    return '/'.join(f'{q/10:g}' for q in p)


@lru_cache(None)
def cutoffs(r,a):
    cp,dist,old=config(r,a)
    rng=np.random.default_rng([70311,r,a])
    scores=[]
    for _ in range(48):
        x=rng.integers(256,size=128)
        scores.extend(dist(s.transmit(x,r,cp,rng))[np.arange(128),x])
    qs=sorted({q for p in pairs(r) for q in p})
    result=dict(zip(qs,map(float,np.quantile(scores,[q/1000 for q in qs]))))
    assert (result[950],result[970],result[990])==(old['agp5'],old['agp'],old['agp1'])
    return result


def ids(r,a):
    # Pick 12 blocks without consulting outcomes, then flag additional diagnostic inputs.
    return [int(v) for v in np.random.default_rng([76051,r,a]).choice(100,N,replace=False)]


@lru_cache(None)
def keys():
    regular=[(r,a,ids(r,a)[j]) for j in range(N) for r,a in GRID]
    seen=set(regular)
    extra=sorted({(r,a,i) for (r,a,i,m),v in original().items()
                  if (r,a) in GRID and v[2]>0 and (r,a,i) not in seen})
    return regular+extra


def policies(r,a,idx):
    # Deterministic order, shuffled by block. Each candidate first pass starts with a new cache.
    rng=np.random.default_rng([33675,r,a,idx])
    starts=list(dict.fromkeys(p[0] for p in pairs(r)))
    rng.shuffle(starts)
    for first in starts:
        rest=[p[1] for p in pairs(r) if p[0]==first]
        rng.shuffle(rest)
        yield first,rest


def screen(key):
    r,a,i=key
    code,cfg,x,w=sample(*key)
    cut=cutoffs(r,a)
    params={q:(cfg[0],cfg[1],{'agp':v}) for q,v in cut.items()}
    out={}
    for first,retries in policies(*key):
        cache={}
        t=now()
        gamma,_,_,_=fast.inner(w,params[first],'agp',None,cache)
        y,ok,it,ext=fast.decode(code,gamma,20)
        initial=[now()-t,int((y!=x).sum()),int(ok),int(it)]
        for retry in retries:
            # Keep both the initial messages and the read cache immutable across branches.
            g,e,prior=gamma,ext,None
            path=[initial]
            while not path[-1][2] and len(path)<20:
                t=now()
                prior=update(g,e,prior,True)
                g,_,_,_=fast.inner(w,params[retry],'agp',prior,cache)
                y,ok,it,e=fast.decode(code,g,20)
                path.append([now()-t,int((y!=x).sum()),int(ok),int(it)])
            out[name((first,retry))]=path
    return dict(key=list(key),extra=i not in ids(r,a),paths=out)


def counts(h):
    return [len(h),sum(u[3] for u in h),h[-1][1],h[-1][2],h[0][1],h[0][3]]


def validate(key,d):
    r,a,i=key
    assert list(key)==d['key'] and d['extra']==(i not in ids(r,a))
    assert set(d['paths'])=={name(p) for p in pairs(r)}
    assert counts(d['paths'][name(DEFAULT)])==original()[r,a,i,'D-AGP'],key
    initial={}
    for p in pairs(r):
        h=d['paths'][name(p)]
        assert 1<=len(h)<=20 and (h[-1][2] or len(h)==20)
        assert initial.setdefault(p[0],h[0])==h[0]
        for j,(t,err,ok,it) in enumerate(h):
            assert 0<t<1e5 and 0<=err<=2048 and 1<=it<=20
            assert (ok==1 and j==len(h)-1) or (ok==0 and err>0 and it==20)


def protocol():
    sig=signature()
    for f in ('__init__.py','screen.py'):
        sig['inputs']['cutoff_depth/'+f]=hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
    sig.update(r=list(DEPTHS),scales={str(r):list(PAPER[r]) for r in DEPTHS},
               methods={str(r):[name(p) for p in pairs(r)] for r in DEPTHS},
               timing='shared within identical first passes, independent retries',per_scale=N,
               indices='12 of 100 without replacement [76051,r,a] plus extra historical failures',
               selection='minimum number of errors over distinct screening and diagnostic blocks, then minimum total time on regular sample')
    return sig


def path(folder,k):
    return folder/('%d-%03d-%04d.json'%k)


def batch(folder,items,sig,job,check):
    if not __debug__:raise RuntimeError('Verification required')
    folder.mkdir(exist_ok=True)
    f=folder/'protocol.json'
    if f.exists():
        assert json.loads(f.read_text())==sig,'Protocol changed'
    else:
        assert not list(folder.glob('*.json'))
        save(f,sig)
    assert len(set(items))==len(items)
    todo=[]
    for k in items:
        file=path(folder,k)
        if file.exists():check(k,json.loads(file.read_text()))
        else:todo.append(k)
    print(folder.name,len(items),'blocks,',len(todo),'pending',flush=True)
    if not todo:return
    t=now()
    with ProcessPoolExecutor(max_workers=WORKERS,mp_context=get_context('spawn'),initializer=base.setup_worker) as pool:
        active={pool.submit(job,k):k for k in todo}
        for j,future in enumerate(as_completed(active),1):
            k=active[future]
            d=future.result()
            check(k,d)
            save(path(folder,k),d)
            if j==1 or j%40==0 or j==len(todo):
                print(j,len(todo),round(now()-t,1),'seconds',flush=True)
    save(ROOT/(folder.name+'-time-%d.json'%len(todo)),dict(blocks=len(todo),seconds=now()-t,workers=WORKERS))


if __name__=='__main__':
    batch(RAW,keys(),protocol(),screen,validate)
