"""Independent paired decodes. Run from the directory containing beta_fine."""
import hashlib, json, platform, sys
from pathlib import Path
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from functools import lru_cache
import numpy as np
from beta_sweep.models import METHODS, calibrate, channel, make_score
from channel_mismatch.run import digest
from depth_curve.model import install, sample, fast, decode, check_path, save, config
from fig14_all import DEPTHS

ROOT=Path(__file__).resolve().parent
BETAS=tuple(range(500,701,25))
WORKERS=6
# r, alpha in hundredths, first input index, sample size
MAIN=[(100,180,3000,100)]


def design(phase):
    if phase=='main':return MAIN, BETAS
    z=json.loads((ROOT/(phase+'.json')).read_text())
    return [tuple(t) for t in z['cells']],tuple(z['betas'])


def kernels(r):
    if r==100:return 'kernels.so'
    return ('fig14_all' if r in DEPTHS else 'depth_curve')+f'/kernels{r}.so'


def signature(phase):
    cells,grid=design(phase)
    sources=['beta_fine/run.py','beta_sweep/models.py','channel_mismatch/run.py',
             'depth_curve/model.py','fig14_all/depth.py','kernels.so','fast.py',
             'study.py','experiment.py','pruning50/run.py','posterior_suite/run.py',
             'tune.py','channel_sim.py','composite_alphabet.py','ldpc_gf256.py',
             'cache/ldpc_N2048_M768_dv2_s0.npz',f'beta_fine/{phase}/calibration.json']
    sources+=[kernels(r) for r,a,i,n in cells]
    if phase!='main':sources.append('beta_fine/'+phase+'.json')
    return dict(phase=phase,workers=WORKERS,python=platform.python_version(),numpy=np.__version__,
                machine=platform.machine(),grid=list(grid),cells=list(map(list,cells)),
                methods=list(METHODS),code=[2048,768,2,0],feedback='posterior',damping=.50,
                max_rounds=20,max_iterations=20,hashes={k:hashlib.sha256((ROOT.parent/k).read_bytes()).hexdigest()
                                                       for k in sources})


def order(i,r,a,grid):
    # Counterbalance slot, predecessor, and decoder order in 2*n blocks.
    n=len(grid)
    rng=np.random.default_rng([17037,r,a,i//(2*n)])
    labels=rng.permutation(grid).tolist()
    offsets=[0]+[(j+1)//2 if j%2 else -(j//2) for j in range(1,n)]
    if (i//n)%2:offsets=offsets[::-1]
    sequence=[]
    for offset in offsets:
        k=(i+offset)%n
        methods=METHODS if (i+k)%2==0 else METHODS[::-1]
        sequence.extend((labels[k],m) for m in methods)
    return sequence


def tasks(phase):
    cells,grid=design(phase)
    assert len(grid)==len(set(grid)) and len(grid)%2==1
    return [(phase,r,a,start+i,i,grid) for i in range(max(t[3] for t in cells))
            for r,a,start,n in cells if i<n]


def path(key):
    phase,r,a,index,_,_=key
    return ROOT/phase/'raw'/f'{r:03}-{a:03}-{index:05}.json'


def validate(key,data):
    phase,r,a,index,i,grid=key
    assert data['key']==list(key[:5]) and len(data['digest'])==64
    assert [(t['b'],t['method']) for t in data['results']]==order(i,r,a,grid)
    for t in data['results']:
        check_path(t['rounds'])
        for u in t['rounds']:
            assert np.isfinite(u['nll']) and u['seconds']+1e-8>=sum(u[k] for k in ('feedback','prep','app','ldpc'))
            if t['method']=='D-APP':assert u['excluded']==0 and u['candidates']==2048*256


@lru_cache(None)
def cuts(phase):
    return {(z['r'],z['a'],round(z['beta']*1000)):z['q97']
            for z in json.loads((ROOT/phase/'calibration.json').read_text())}


@lru_cache(None)
def model(phase,r,a,b):
    cp=channel(a,f'{b/1000:.3f}')
    return cp,make_score(cp),dict(agp=cuts(phase)[r,a,b])


def warm(phase):
    install()
    cells,grid=design(phase)
    for r,a,_,_ in cells:
        for b in grid:model(phase,r,a,b)
        code,cfg,x,w=sample(r,a,97654)
        for mode in ('agp','full'):
            g,*_=fast.inner(w[:1],model(phase,r,a,grid[0]),mode)
            fast.decode(code,np.tile(g,(16,1)),1)


def job(key):
    phase,r,a,index,i,grid=key
    code,physical,x,w=sample(r,a,index)
    h=digest(x,w)
    results=[]
    for b,m in order(i,r,a,grid):
        cfg=model(phase,r,a,b)
        assert all(cfg[0][k]==physical[0][k] for k in ('Dmin','Dmax','p_s'))
        cut=cfg[2]['agp'] if m=='D-AGP' else None
        history=decode((code,cfg,x,w),(cut,cut))
        results.append(dict(b=b,method=m,rounds=history))
    assert digest(x,w)==h
    return dict(key=list(key[:5]),digest=h,results=results)


def main(phase):
    assert __debug__
    folder=ROOT/phase
    (folder/'raw').mkdir(parents=True,exist_ok=True)
    cells,grid=design(phase)
    cal=folder/'calibration.json'
    if not cal.exists():
        items=[(r,a,f'{b/1000:.3f}') for r,a,start,n in cells for b in grid]
        with ProcessPoolExecutor(WORKERS,mp_context=get_context('spawn')) as pool:
            save(cal,list(pool.map(calibrate,items)))
    assert len(cuts(phase))==len(cells)*len(grid)
    sig=signature(phase)
    pin=folder/'protocol.json'
    if pin.exists():assert sig==json.loads(pin.read_text())
    else:
        assert not list((folder/'raw').glob('*.json'))
        save(pin,sig)
    jobs=[]
    for key in tasks(phase):
        if path(key).exists():validate(key,json.loads(path(key).read_text()))
        else:jobs.append(key)
    if not jobs:return
    print(phase,len(jobs),'blocks',2*len(grid)*len(jobs),'decodes',flush=True)
    start=perf_counter()
    with ProcessPoolExecutor(WORKERS,mp_context=get_context('spawn'),initializer=warm,initargs=(phase,)) as pool:
        todo={pool.submit(job,k):k for k in jobs}
        for j,f in enumerate(as_completed(todo),1):
            key=todo[f]
            d=f.result()
            validate(key,d)
            save(path(key),d)
            print(phase,j,len(jobs),key[1:4],round(perf_counter()-start,1),flush=True)
    save(folder/f'time-{len(jobs)}.json',dict(wall_s=perf_counter()-start,blocks=len(jobs)))


if __name__=='__main__':main(sys.argv[1])
