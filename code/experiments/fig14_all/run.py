"""Run every published condition below r=100, sharing only identical first passes."""
import hashlib
import json
from time import perf_counter
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor, as_completed
from . import ROOT, PAPER, TRIALS, DEPTHS
from .low import manifest, WORKERS
from .depth import sample, install, config, code_for
from posterior_suite.run import family, check, save

RAW = ROOT/'shallow'
CELLS = tuple((r,a) for r in DEPTHS[:-1] for a in PAPER[r])


def protocol():
    sig=manifest()
    for f in ['run.py','depth.py','build.py']+[f'kernels{r}.so' for r in DEPTHS[:-1]]:
        sig['inputs']['fig14_all/'+f]=hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
    sig.update(scales=list(map(list,CELLS)),r=list(DEPTHS[:-1]),timing='shared first round per family',
               stream='[481203, 100*alpha, index, r]')
    return sig


def path(key):
    return RAW / ('%02d-%03d-%03d.json'%key)


def init():
    install()
    code_for(0)


def job(key):
    r,a,i=key
    inputs=sample(r,a,i)
    order = i+CELLS.index((r,a))
    # Balance order by block. Damping begins after the common first pass.
    paths={}
    for mode in (('full','agp') if order%2==0 else ('agp','full')):
        paths.update(family(inputs, mode, (False,True) if (order//2)%2==0 else (True,False)))
    return dict(design=f'depth{r}',r=r,a100=a,index=i,feedback='posterior',
                threshold=float(inputs[1][2]['agp']),paths=paths)


def validate(key,d):
    r,a,i=key
    assert r==d['r'] and (r,a) in CELLS and 0<=i<TRIALS
    assert 0<d['threshold']<100
    check((f'depth{r}',a,i),d)


def main():
    if not __debug__: raise RuntimeError('Enable assertions')
    RAW.mkdir(exist_ok=True)
    sig=protocol()
    out=ROOT/'protocol_shallow.json'
    if out.exists():
        assert sig==json.loads(out.read_text())
    else:
        assert not list(RAW.glob('*.json'))
        save(out,sig)
    pending=[]
    for i in range(TRIALS):
        for r,a in CELLS:
            key=r,a,i
            if path(key).exists(): validate(key,json.loads(path(key).read_text()))
            else: pending.append(key)
    if not pending:
        print('All lower-depth checkpoints verified.')
        return
    print(len(pending),'matched blocks on',WORKERS,'workers',flush=True)
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS,mp_context=get_context('spawn'),initializer=init) as pool:
        active={pool.submit(job,key):key for key in pending}
        for j,future in enumerate(as_completed(active),1):
            data=future.result()
            key=active[future]
            validate(key,data)
            save(path(key),data)
            if j in (1,39,78) or not j%100 or j==len(active):
                print(j,len(active),round(perf_counter()-start,1),flush=True)
    save(ROOT/('time_shallow-%d.json'%len(pending)),dict(blocks=len(pending),workers=WORKERS,wall_s=perf_counter()-start))


if __name__=='__main__': main()
