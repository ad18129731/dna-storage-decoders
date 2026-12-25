"""Extend the original paired mismatch cohort. No changes to production code."""
import os
for k in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from time import perf_counter as clock
from functools import lru_cache
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np, platform, hashlib, json, sys
from fig14_all.depth import install,sample,config
from channel_mismatch import run as old
from beta_sweep.models import make_score
from pruning50.run import decode,check_path
from posterior_suite.run import save
import study as s
ROOT=Path(__file__).resolve().parent
CELLS=old.CELLS
METHODS=old.METHODS
# Assumed indel multiplier, substitution multiplier, optional insertion share.
PROFILES={'indel120':(1.2,1.,None),'sub120':(1.,1.2,None),'even120':(1.2,1.2,.50)}
def params(a,fi,fs,beta=None):
    truth=s.channel_params(1,a/100,128)
    cp=s.channel_params(1,(a/100)*fs,128)
    p=s.channel_params(1,(a/100)*fi,128)
    cp.update({k:truth[k] for k in ('Dmin','Dmax')})
    cp.update({k:p[k] for k in ('p_ins','p_del')})
    if beta is not None:
        t=cp['p_ins']+cp['p_del']
        cp.update(p_ins=t*beta,p_del=t*(1-beta))
    assert np.isclose(cp['p_ins']+cp['p_del'],.057*fi*a/100)
    assert np.allclose(cp['p_sub'].sum(0),1) and np.allclose(np.diag(cp['p_sub']),1-.043*fs*a/100)
    return cp
def calibrate(key):
    r,a,p,fi,fs,beta=key
    cp=params(a,fi,fs,beta)
    f=make_score(cp)
    rng=np.random.default_rng([70311,r,a])
    d=[]
    for _ in range(48):
        x=rng.integers(256,size=128)
        y=s.transmit(x,r,cp,rng)
        d.extend(f(y)[np.arange(128),x])
    return dict(r=r,a=a,profile=p,fi=fi,fs=fs,beta=beta,pi=cp['p_ins'],pd=cp['p_del'],ps=cp['p_s'],lo=cp['Dmin'],hi=cp['Dmax'],q97=float(np.quantile(d,.97)),q99=float(np.quantile(d,.99)))
@lru_cache(None)
def receiver(r,a,p):
    u=next(t for t in json.loads((ROOT/'calibration.json').read_text()) if (t['r'],t['a'],t['profile'])==(r,a,p))
    cp=params(a,*PROFILES[p])
    return cp,make_score(cp),{'agp':u['q97']}
def job(key):
    r,a,i,p=key
    code,true,x,w=sample(r,a,i)
    base=json.loads(old.path((r,a,i)).read_text())
    stamp=old.digest(x,w)
    assert stamp==base['digest']
    cfg=receiver(r,a,p)
    assert all(cfg[0][k]==true[0][k] for k in ('Dmin','Dmax'))
    record=dict(key=list(key),digest=stamp,methods={})
    for m in METHODS[::1 if (i+list(PROFILES).index(p)+int(r==100))%2==0 else -1]:
        cut=cfg[2]['agp'] if m=='D-AGP' else None
        h=decode((code,cfg,x,w),(cut,cut))
        record['methods'][m]=h
        assert old.digest(x,w)==stamp
    return record
def validate(d,key):
    r,a,i,p=key
    assert d['key']==list(key) and set(d['methods'])==set(METHODS)
    assert d['digest']==json.loads(old.path((r,a,i)).read_text())['digest']
    for m,h in d['methods'].items():
        check_path(h)
        assert all(np.isfinite(u['nll']) for u in h)
        if m=='D-APP': assert all(u['excluded']==0 and u['candidates']==2048*256 for u in h)
def raw(k):return ROOT/'raw'/('%03d-%03d-%03d-%s.json'%k)
def signature():
    base=json.loads((ROOT.parent/'channel_mismatch/protocol.json').read_text())
    files={f:hashlib.sha256((ROOT.parent/f).read_bytes()).hexdigest() for f in [*base['files'],'beta_sweep/models.py','mismatch_study/run.py','mismatch_study/calibration.json']}
    assert all(files[k]==v for k,v in base['files'].items())
    return dict(hashes=files,methods=list(METHODS),cells=[list(x) for x in CELLS],profiles={k:list(v) for k,v in PROFILES.items()},python=platform.python_version(),numpy=np.__version__,arch=platform.machine(),seed=0,damping=.5,feedback='posterior',max_rounds=20,max_iterations=20)
def main(n,nworkers):
    assert __debug__ and 0<n<=20
    (ROOT/'raw').mkdir(exist_ok=True)
    start=clock()
    with ProcessPoolExecutor(nworkers,mp_context=get_context('spawn'),initializer=install) as pool:
        cal=ROOT/'calibration.json'
        if not cal.exists():save(cal,list(pool.map(calibrate,[(r,a,p,*v) for r,a in CELLS for p,v in PROFILES.items()])))
        path=ROOT/'protocol.json'
        sig=signature()
        if path.exists():assert sig==json.loads(path.read_text())
        else:save(path,sig)
        todo=[]
        for i in range(n):
            for j in range(3):
                for r,a in CELLS[::-1]:
                    key=(r,a,i,list(PROFILES)[(i+j)%3])
                    if raw(key).exists():validate(json.loads(raw(key).read_text()),key)
                    else:todo.append(key)
        print('Jobs:',len(todo),'target n:',n,flush=True)
        jobs={pool.submit(job,k):k for k in todo}
        for i,f in enumerate(as_completed(jobs),1):
            k=jobs[f];d=f.result();validate(d,k);save(raw(k),d)
            print(i,k,[(m,len(h),h[-1]['errors']) for m,h in d['methods'].items()],round(clock()-start,2),flush=True)
    if todo:save(ROOT/f'timing_{n}_{len(todo)}.json',dict(total_seconds=clock()-start,workers=nworkers,profiles_and_blocks=len(todo)))
if __name__=='__main__':main(*map(int,sys.argv[1:]))
