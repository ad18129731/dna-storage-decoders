"""Run two existing decoders on matched inputs, with checkpoint validation."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import csv
from functools import lru_cache
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import platform
from time import perf_counter
import numpy as np
from fig14_all.depth import install,sample
from pruning50.run import decode,check_path
from posterior_suite.run import save
from .models import CELLS,PROFILES,METHODS,receiver,metadata

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'raw'
COUNT=20
WORKERS=4
# Balanced execution order: each profile occurs equally often in every slot.
def order(key):
    r,a,i=key
    j=CELLS.index((r,a))
    direction=1 if (i//5)%2==0 else -1
    return [PROFILES[(i+j+direction*t)%5] for t in range(5)]


def method_order(key,p):
    return METHODS if (key[2]+PROFILES.index(p)+CELLS.index(key[:2]))%2==0 else METHODS[::-1]


def signature():
    files=['channel_mismatch/models.py','channel_mismatch/run.py','fig14_all/depth.py',
           'fig14_all/blocks.csv','fig14_all/kernels50.so','kernels.so','fast.py',
           'pruning50/run.py','posterior_suite/run.py','study.py','experiment.py','tune.py',
           'ldpc_gf256.py','channel_sim.py','composite_alphabet.py','cache/ldpc_N2048_M768_dv2_s0.npz']
    return dict(models=[metadata(r,a,p) for r,a in CELLS for p in PROFILES],
                n=COUNT,methods=list(METHODS),workers=WORKERS,
                python=platform.python_version(),numpy=np.__version__,arch=platform.machine(),
                seed=0,feedback='posterior',damping=.5,max_rounds=20,max_iterations=20,
                files={f:hashlib.sha256((ROOT.parent/f).read_bytes()).hexdigest() for f in files})


@lru_cache(None)
def references():
    with (ROOT.parent/'fig14_all/blocks.csv').open() as stream:
        return {(int(b['r']),round(float(b['alpha'])*100),int(b['index']),b['method']):
                tuple(int(b[k]) for k in ('rounds','iterations','errors','syndrome_zero',
                                          'first_errors','first_iterations'))
                for b in csv.DictReader(stream) if b['method'] in METHODS}


def digest(x,words):
    h=hashlib.sha256(x.tobytes())
    for w in words:
        for y in w:
            h.update(len(y).to_bytes(2,'little'))
            h.update(y.astype('uint8').tobytes())
    return h.hexdigest()


def path(key):
    r,a,i=key
    return RAW/f'{r:03}-{a:03}-{i:03}.json'


def validate(key,d):
    assert tuple(d['key'])==key and list(d['profiles'])==order(key)
    for p,arms in d['profiles'].items():
        assert list(arms)==list(method_order(key,p))
        for m,h in arms.items():
            check_path(h)
            assert all(np.isfinite(u['nll']) for u in h)
            if m=='D-APP':
                assert all(u['candidates']==2048*256 and u['excluded']==0 for u in h)
            if p=='matched':
                got=(len(h),sum(u['it'] for u in h),h[-1]['errors'],h[-1]['ok'],h[0]['errors'],h[0]['it'])
                assert got==references()[*key,m],(key,m,got,references()[*key,m])


def initialize():
    install()
    references()
    for r,a in CELLS:
        for p in PROFILES:receiver(r,a,p)
        code,cfg,x,w=sample(r,a,9999)
        from fig14_all.depth import fast
        for mode in ('agp','full'):
            gamma,*_=fast.inner(w[:1],cfg,mode)
            fast.decode(code,np.tile(gamma,(16,1)),1)


def job(key):
    r,a,i=key
    code,true_cfg,x,w=sample(*key)
    stamp=digest(x,w)
    lo,hi=true_cfg[0]['Dmin'],true_cfg[0]['Dmax']
    assert all(128+lo<=len(y)<=128+hi for word in w for y in word)
    d=dict(key=key,digest=stamp,profiles={})
    for p in order(key):
        cfg=receiver(r,a,p)
        assert (cfg[0]['Dmin'],cfg[0]['Dmax'])==(lo,hi)
        paths={}
        for m in method_order(key,p):
            cut=None if m=='D-APP' else cfg[2]['agp']
            paths[m]=decode((code,cfg,x,w),(cut,cut))
        d['profiles'][p]=paths
        assert digest(x,w)==stamp
    validate(key,d)
    return d


def main():
    assert __debug__
    RAW.mkdir(exist_ok=True)
    stamp=ROOT/'protocol.json'
    sig=signature()
    if stamp.exists():assert sig==json.loads(stamp.read_text())
    else:
        assert not list(RAW.glob('*.json'))
        save(stamp,sig)
    tasks=[]
    for i in range(COUNT):
        for r,a in CELLS:
            k=(r,a,i)
            if path(k).exists():validate(k,json.loads(path(k).read_text()))
            else:tasks.append(k)
    if not tasks:return
    print('Starting',len(tasks),'matched blocks, 10 decodes each',flush=True)
    start=perf_counter()
    with ProcessPoolExecutor(WORKERS,mp_context=get_context('spawn'),initializer=initialize) as pool:
        futures={pool.submit(job,key):key for key in tasks}
        for n,f in enumerate(as_completed(futures),1):
            key=futures[f]
            d=f.result()
            validate(key,d)
            save(path(key),d)
            print(n,len(tasks),key,round(perf_counter()-start,1),'s',flush=True)
    save(ROOT/f'timing-{len(tasks)}.json',dict(wall_s=perf_counter()-start,blocks=len(tasks)))


if __name__=='__main__':main()
