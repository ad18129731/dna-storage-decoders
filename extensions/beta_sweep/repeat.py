"""Independent fixed-size repeat of the high-noise comparison on fresh inputs."""
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from time import perf_counter
from . import stress
from .models import ROOT, WORKERS
from posterior_suite.run import save

N=24
OFFSET=stress.N
PIN=ROOT/'repeat_protocol.json'
DIR=ROOT/'repeat'


def signature():
    sig=stress.signature()
    sig.update(phase='repeat',blocks=N,start=stress.FIRST+OFFSET,
               selection='Repeat every stress arm on 24 new blocks, keeping the original 12 separate.')
    sig['hashes']['beta_sweep/repeat.py']=hashlib.sha256((ROOT/'repeat.py').read_bytes()).hexdigest()
    return sig


def path(i):
    return DIR/stress.path(i+OFFSET).name


def validate(i,d):
    assert d['key'][0]=='repeat'
    stress.validate(i+OFFSET,dict(d,key=['stress',*d['key'][1:]]))


def main():
    assert __debug__
    assert json.loads(stress.PIN.read_text())==stress.signature()
    for j in range(OFFSET):stress.validate(j,json.loads(stress.path(j).read_text()))
    DIR.mkdir(exist_ok=True)
    sig=signature()
    if PIN.exists():assert sig==json.loads(PIN.read_text())
    else:
        assert not list(DIR.glob('*.json'))
        save(PIN,sig)
    tasks=[]
    for i in range(N):
        if path(i).exists():validate(i,json.loads(path(i).read_text()))
        else:tasks.append(i)
    if not tasks:return
    t=perf_counter()
    with ProcessPoolExecutor(WORKERS,mp_context=get_context('spawn'),initializer=stress.start) as pool:
        jobs={pool.submit(stress.job,i+OFFSET):i for i in tasks}
        for j,key in enumerate(as_completed(jobs),1):
            d=key.result()
            i=jobs[key]
            stress.validate(i+OFFSET,d)
            d['key'][0]='repeat'
            validate(i,d)
            save(path(i),d)
            print(j,'of',len(tasks),'completed',round(perf_counter()-t,1),flush=True)
    save(ROOT/f'timing-repeat-{len(tasks)}.json',dict(blocks=len(tasks),wall_s=perf_counter()-t))


if __name__=='__main__':main()
