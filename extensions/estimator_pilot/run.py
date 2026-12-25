"""Balanced, independently timed three-way estimator comparison for D-AGP."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import permutations
from multiprocessing import get_context
from time import perf_counter
import hashlib, csv, json, platform

from .models import *
from fig14_all.depth import sample, install, config, code_for, fast
from pruning50.run import decode, check_path
from posterior_suite.run import save

RAW=ROOT/'raw'
ORDERS=tuple(permutations(METHODS))
WORKERS=4


def protocol():
    sources=['kernels.so','fig14_all/kernels50.so','fig14_all/depth.py',
             'pruning50/run.py','study.py','tune.py','experiment.py',
             'channel_sim.py','composite_alphabet.py','ldpc_gf256.py','fast.py',
             'cache/ldpc_N2048_M768_dv2_s0.npz','posterior_suite/run.py',
             'estimator_pilot/fit.cpp','estimator_pilot/fit.so',
             'estimator_pilot/models.py','estimator_pilot/calibrate.py','estimator_pilot/run.py']
    sources += [f'estimator_pilot/calibration_{r}_{a}.json' for r,a in CELLS]
    return dict(hashes={f:hashlib.sha256((ROOT.parent/f).read_bytes()).hexdigest() for f in sources},
                workers=WORKERS,numpy=np.__version__,python=platform.python_version(),
                arch=platform.machine(),cells=list(map(list,CELLS)),count=COUNT,
                cutoff=.97,train=96,calibrate=48,matrix_seed=0,feedback='posterior',damping=.5,
                iterations=20,max_rounds=20,seed='[481203,a,i] + ([r] if r != 100 else [])')


@lru_cache(None)
def params(r,a):
    d=json.loads((ROOT/f'calibration_{r}_{a}.json').read_text())
    assert d['Ridge']['cut']==config(r,a)[2]['agp']
    return d


def path(key):
    r,a,i=key
    return RAW/f'{r:03}-{a:03}-{i:03}.json'


def init():
    install()
    code_for(0)
    for r,a in CELLS:
        params(r,a)
        design(r,a)
    for r,a in CELLS[::2]:
        code,cfg,x,words=sample(r,a,9999)
        for m in METHODS:
            p=params(r,a)[m]
            fn=cfg[1] if m=='Ridge' else scorer(design(r,a),m,p,[])
            g,*_=fast.inner(words[:1],(cfg[0],fn,{'agp':p['cut']}),'agp')
            fast.decode(code,np.tile(g,(16,1)),1)


def job(key):
    r,a,i=key
    code,cfg,x,words=sample(*key)
    order=ORDERS[(i+CELLS.index((r,a)))%len(ORDERS)]
    h=hashlib.sha256(x.tobytes())
    for w in words:
        for y in w:
            h.update(len(y).to_bytes(2,'little'))
            h.update(y.astype('uint8').tobytes())
    paths={}
    convergence={}
    for m in order:
        p=params(r,a)[m]
        stats=[]
        fn=cfg[1] if m=='Ridge' else scorer(design(r,a),m,p,stats)
        inputs=code,(cfg[0],fn,cfg[2]),x,words
        paths[m]=decode(inputs,(p['cut'],p['cut']))
        check_path(paths[m])
        if m!='Ridge':
            assert len(stats)==16
            convergence[m]=stats
    return dict(key=key,observations=h.hexdigest(),order=order,paths=paths,solvers=convergence)


def reference():
    with (ROOT.parent/'fig14_all/blocks.csv').open() as f:
        return {(int(b['r']),round(100*float(b['alpha'])),int(b['index'])):
                tuple(int(b[k]) for k in ('rounds','iterations','errors','syndrome_zero'))
                for b in csv.DictReader(f) if b['method']=='D-AGP'}


def validate(key,d,ref):
    assert tuple(d['key'])==key and set(d['paths'])==set(METHODS)
    assert list(d['paths'])==list(d['order'])
    for h in d['paths'].values():check_path(h)
    h=d['paths']['Ridge']
    replay=(len(h),sum(t['it'] for t in h),h[-1]['errors'],h[-1]['ok'])
    assert replay==ref[key],(key,replay,ref[key])


def main():
    RAW.mkdir(exist_ok=True)
    meta=ROOT/'protocol.json'
    sig=protocol()
    if meta.exists(): assert sig==json.loads(meta.read_text())
    else:
        assert not list(RAW.glob('*.json'))
        save(meta,sig)
    ref=reference()
    todo=[]
    for i in range(COUNT):
        for key in [(*cell,i) for cell in CELLS]:
            if path(key).exists():validate(key,json.loads(path(key).read_text()),ref)
            else:todo.append(key)
    if not todo: return
    start=perf_counter()
    print('Starting',len(todo),'matched blocks',flush=True)
    with ProcessPoolExecutor(WORKERS,mp_context=get_context('spawn'),initializer=init) as pool:
        futures={pool.submit(job,key):key for key in todo}
        for n,f in enumerate(as_completed(futures),1):
            key=futures[f]
            d=f.result()
            save(path(key),d)
            validate(key,d,ref)
            if n==1 or n%4==0:
                print(n,'/',len(todo),round(perf_counter()-start,1),'s',flush=True)
    save(ROOT/f'timing-{len(todo)}.json',dict(wall_seconds=perf_counter()-start,n=len(todo)))
if __name__=='__main__':main()
