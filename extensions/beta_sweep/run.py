"""Interleaved matched decodes with independent first and confirmation samples."""
import hashlib
import json
import platform
import sys
from concurrent.futures import ProcessPoolExecutor,as_completed
from multiprocessing import get_context
from time import perf_counter
from functools import lru_cache
from pathlib import Path
import numpy as np
from channel_mismatch.run import digest
from fig14_all.depth import install,sample,fast
from pruning50.run import decode,check_path
from posterior_suite.run import save
from .models import ROOT,CELLS,BETAS,METHODS,BASE,SCREEN_N,CONFIRM_N,START,WORKERS,calibrate,receiver

CAL=ROOT/'calibration.json'
CHOICE=ROOT/'selection.json'
# A balanced Latin square visits all eight beta values in every slot.
LATIN=(0,1,7,2,6,3,5,4)


def prepare():
    if CAL.exists(): return
    keys=[(r,a,b) for r,a in CELLS for b in BETAS]
    with ProcessPoolExecutor(WORKERS,mp_context=get_context('spawn')) as pool:
        calibration=list(pool.map(calibrate,keys))
    save(CAL,calibration)


def protocol(phase):
    files=['beta_sweep/models.py','beta_sweep/run.py','beta_sweep/calibration.json',
           'channel_mismatch/run.py','channel_mismatch/models.py','fig14_all/depth.py',
           'fig14_all/kernels50.so','kernels.so','fast.py','study.py','experiment.py',
           'pruning50/run.py','posterior_suite/run.py','tune.py','channel_sim.py',
           'composite_alphabet.py','ldpc_gf256.py','cache/ldpc_N2048_M768_dv2_s0.npz']
    if phase=='confirm':files+=['beta_sweep/selection.json','beta_sweep/select.py']
    return dict(phase=phase,hashes={f:hashlib.sha256((ROOT.parent/f).read_bytes()).hexdigest() for f in files},
                arch=platform.machine(),python=platform.python_version(),numpy=np.__version__,
                workers=WORKERS,methods=list(METHODS),betas=list(BETAS),cells=list(map(list,CELLS)),
                start=START[phase],blocks=SCREEN_N if phase=='sweep' else CONFIRM_N,
                feedback='posterior',damping=.5,iterations=20,rounds=20,ldpc_seed=0,
                selection='Per depth and method, challenge 0.50 with the best other failure count (ties by total seconds) and the fastest other total seconds (ties by failures), pooling the three scales.')


@lru_cache(None)
def selected():
    return json.loads(CHOICE.read_text())


def sequence(phase,r,a,i):
    ci=CELLS.index((r,a))
    if phase=='sweep':
        labels=[BETAS[(i+ci+v)%len(BETAS)] for v in LATIN]
        return [(b,m) for b in labels for m in
                (METHODS if (i+BETAS.index(b)+ci)%2==0 else METHODS[::-1])]
    seq=[]
    for m in (METHODS if (i+ci)%2==0 else METHODS[::-1]):
        chosen=selected()[str(r)][m]
        labels=list(dict.fromkeys([BASE,chosen['reliability'],chosen['speed']]))
        n=len(labels)
        shift=(i+ci+METHODS.index(m))%n
        order=labels[shift:]+labels[:shift]
        seq.extend((b,m) for b in order)
    return seq


def keys(phase):
    n=SCREEN_N if phase=='sweep' else CONFIRM_N
    return [(phase,r,a,i) for i in range(n) for r,a in CELLS]


def path(key):
    phase,r,a,i=key
    return ROOT/phase/f'{r:03}-{a:03}-{i:03}.json'


def validate(key,d):
    phase,r,a,i=key
    assert tuple(d['key'])==key and d['index']==START[phase]+i
    assert [(t['beta'],t['method']) for t in d['results']]==sequence(*key)
    for t in d['results']:
        h=t['rounds']
        check_path(h)
        assert all(np.isfinite(v['nll']) for v in h)
        if t['method']=='D-APP':
            assert all(v['candidates']==2048*256 and v['excluded']==0 for v in h)


def init():
    install()
    for r,a in CELLS:
        for b in BETAS:receiver(r,a,b)
    for r,a in CELLS[:2]:
        code,cfg,x,words=sample(r,a,9999)
        for mode in ('agp','full'):
            g,*_=fast.inner(words[:1],cfg,mode)
            fast.decode(code,np.tile(g,(16,1)),1)


def job(key):
    phase,r,a,i=key
    index=START[phase]+i
    code,cfg,x,w=sample(r,a,index)
    stamp=digest(x,w)
    d=dict(key=key,index=index,digest=stamp,results=[])
    for b,m in sequence(*key):
        assumed=receiver(r,a,b)
        cut=assumed[2]['agp'] if m=='D-AGP' else None
        assert (cfg[0]['Dmin'],cfg[0]['Dmax'])==(assumed[0]['Dmin'],assumed[0]['Dmax'])
        h=decode((code,assumed,x,w),(cut,cut))
        d['results'].append(dict(beta=b,method=m,rounds=h))
    assert digest(x,w)==stamp
    validate(key,d)
    return d


def main(phase):
    assert __debug__ and phase in START
    root=ROOT/phase
    root.mkdir(exist_ok=True)
    prepare()
    sig=protocol(phase)
    pin=ROOT/f'{phase}_protocol.json'
    if pin.exists():assert json.loads(pin.read_text())==sig
    else:
        assert not list(root.glob('*.json'))
        save(pin,sig)
    tasks=[]
    for k in keys(phase):
        if path(k).exists():validate(k,json.loads(path(k).read_text()))
        else:tasks.append(k)
    if not tasks:return
    start=perf_counter()
    print('Start',phase,len(tasks),'blocks',sum(len(sequence(*k)) for k in tasks),'decodes',flush=True)
    with ProcessPoolExecutor(WORKERS,mp_context=get_context('spawn'),initializer=init) as pool:
        todo={pool.submit(job,k):k for k in tasks}
        for n,f in enumerate(as_completed(todo),1):
            key=todo[f]
            d=f.result()
            validate(key,d)
            save(path(key),d)
            print(n,len(todo),key[1:],round(perf_counter()-start,1),flush=True)
    save(ROOT/f'timing-{phase}-{len(tasks)}.json',dict(blocks=len(tasks),wall_s=perf_counter()-start))


if __name__=='__main__':main(sys.argv[1])
