"""Additional exploratory test at 100 reads, separate from the original averages."""
import hashlib
import json
from itertools import permutations
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from .models import ROOT, METHODS, WORKERS, calibrate, cuts, receiver
from .run import protocol, init, sample, digest, decode, check_path, save, np

DEPTH=100
SCALE=180
LABELS=('0.50','0.55','0.60')
N=12
FIRST=2200
DIR=ROOT/'stress'
CAL=ROOT/'stress_calibration.json'
PIN=ROOT/'stress_protocol.json'


def configure():
    cal=json.loads(CAL.read_text())
    assert [(d['r'],d['a'],d['label']) for d in cal]==[(DEPTH,SCALE,b) for b in LABELS]
    cuts().update({(DEPTH,SCALE,d['label']):d['q97'] for d in cal})


def start():
    configure()
    init()


def signature():
    sig=protocol('sweep')
    for f in (CAL,ROOT/'stress.py'):
        sig['hashes'][str(f.relative_to(ROOT.parent))]=hashlib.sha256(f.read_bytes()).hexdigest()
    sig.update(phase='stress',start=FIRST,blocks=N,betas=list(LABELS),cells=[[DEPTH,SCALE]],
               selection='Extra high-noise setting after zero failures across 0.50, 0.55 and 0.60 at 100 reads in the initial sweep.')
    return sig


def order(i):
    # All six permutations twice, with the two method orders reversed on the repeat.
    return [(b,m) for slot,b in enumerate(list(permutations(LABELS))[i%6])
            for m in (METHODS if (i//6+slot)%2==0 else METHODS[::-1])]


def validate(i,d):
    assert d['key']==['stress',DEPTH,SCALE,i] and d['index']==FIRST+i
    assert [(z['beta'],z['method']) for z in d['results']]==order(i)
    for z in d['results']:
        check_path(z['rounds'])
        for u in z['rounds']:
            assert np.isfinite(u['nll'])
            assert u['seconds']+1e-8>=u['prep']+u['app']+u['ldpc']+u['feedback']
            if z['method']=='D-APP':assert u['excluded']==0 and u['candidates']==2048*256


def job(i):
    code,physical,x,w=sample(DEPTH,SCALE,FIRST+i)
    h=digest(x,w)
    results=[]
    for b,m in order(i):
        model=receiver(DEPTH,SCALE,b)
        assert all(model[0][k]==physical[0][k] for k in ('Dmin','Dmax','p_s'))
        cut=model[2]['agp'] if m=='D-AGP' else None
        rounds=decode((code,model,x,w),(cut,cut))
        results.append(dict(beta=b,method=m,rounds=rounds))
    assert digest(x,w)==h
    return dict(key=['stress',DEPTH,SCALE,i],index=FIRST+i,digest=h,results=results)


def path(i):
    return DIR/f'{DEPTH}-{SCALE}-{i:03}.json'


def main():
    assert __debug__
    DIR.mkdir(exist_ok=True)
    if not CAL.exists():save(CAL,[calibrate((DEPTH,SCALE,b)) for b in LABELS])
    configure()
    sig=signature()
    if PIN.exists():assert sig==json.loads(PIN.read_text())
    else:
        assert not list(DIR.glob('*.json'))
        save(PIN,sig)
    missing=[]
    for i in range(N):
        if path(i).exists():validate(i,json.loads(path(i).read_text()))
        else:missing.append(i)
    if not missing:return
    print('Stress test',len(missing),'blocks')
    t=perf_counter()
    with ProcessPoolExecutor(WORKERS,mp_context=get_context('spawn'),initializer=start) as pool:
        jobs={pool.submit(job,i):i for i in missing}
        for key in as_completed(jobs):
            d=key.result()
            i=jobs[key]
            validate(i,d)
            save(path(i),d)
            print('Completed',i,round(perf_counter()-t,1),flush=True)
    save(ROOT/f'timing-stress-{len(missing)}.json',dict(blocks=len(missing),wall_s=perf_counter()-t))


if __name__=='__main__':main()
