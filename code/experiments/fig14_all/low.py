"""Complete the r=100 independently timed waterfall, using the unchanged driver."""
import json
import hashlib
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from . import ROOT, LOW, HIGH, METHODS, TRIALS
from posterior_waterfall.run import base, protocol, WORKERS
from posterior_suite.run import save

DIR = ROOT/'depth100'


def init():
    # Appending keeps the original method rotation on the previous 7 scales.
    base.alphas = list(HIGH + LOW)
    base.init()


def job(key):
    a,i = key
    rows = base.job(key)
    return dict(r=100,a100=a,index=i,rows=rows,threshold=float(base.models[a][2]['agp']))


def validate(key,d):
    a,i=key
    assert (d['a100'],d['index'],d['r']) == (a,i,100)
    assert len(d['rows']) == 4 and 0 < d['threshold'] < 100
    pairs={}
    for j,(row,k) in enumerate(zip(d['rows'],(0,1,3,2)),1):
        m=METHODS[(i+(HIGH+LOW).index(a)+k)%4]
        assert row[:4]==[a,i,j,m]
        t,n,it,err,ok,fe,fi=row[4:]
        assert 0<t<1e5 and 1<=n<=20 and (n-1)*20<it<=n*20
        assert ok in (0,1) and (ok or (err>0 and it==400))
        assert 0<=err<=2048 and 0<=fe<=2048 and 1<=fi<=20
        if n==1: assert (fe,fi)==(err,it)
        else: assert fe>0 and fi==20
        pairs[m]=(fe,fi)
    assert pairs['Full APP']==pairs['D-APP'] and pairs['AGP']==pairs['D-AGP']


def manifest():
    prev=protocol()
    if prev!=json.loads((ROOT.parent/'posterior_waterfall/protocol.json').read_text()):
        raise RuntimeError('Original waterfall inputs have changed')
    prev['scales']=list(LOW)
    for f in ('__init__.py','low.py'):
        prev['inputs']['fig14_all/'+f]=hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
    return prev


def path(key):
    return DIR/('%03d-%03d.json'%key)


def main():
    if not __debug__: raise RuntimeError('Enable assertions')
    DIR.mkdir(exist_ok=True)
    p=ROOT/'protocol100.json'
    sig=manifest()
    if p.exists():
        assert sig==json.loads(p.read_text())
    else:
        assert not list(DIR.glob('*.json'))
        save(p,sig)
    pending=[]
    for i in range(TRIALS):
        for a in reversed(LOW):
            key=(a,i)
            if path(key).exists(): validate(key,json.loads(path(key).read_text()))
            else: pending.append(key)
    if not pending:
        print('All independent r=100 measurements verified.')
        return
    print(len(pending),'matched cases on',WORKERS,'workers',flush=True)
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS,mp_context=get_context('spawn'),initializer=init) as pool:
        active={pool.submit(job,key):key for key in pending}
        for j,future in enumerate(as_completed(active),1):
            d=future.result()
            key=active[future]
            validate(key,d)
            save(path(key),d)
            if j==1 or not j%100 or j==len(active):
                print(j,len(active),round(perf_counter()-start,1),flush=True)
    save(ROOT/('time100-%d.json'%len(pending)),dict(blocks=len(pending),workers=WORKERS,wall_s=perf_counter()-start))


if __name__=='__main__': main()
