"""Matched calibration, using a separate stream for policy fitting."""
from pathlib import Path
import json, math, csv, time
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
from fig14_all.depth import install,config,sample,fast,s,np,code_for
from posterior_suite.run import update
from pruning50.run import setup_worker
ROOT=Path(__file__).resolve().parent
GRID=[(50,a) for a in [75,90,95,100]]+[(80,a) for a in [95,110,115,120]]+[(100,a) for a in [105,120,130,135]]
QS=[90,95,97,99,99.9]
FIX=-math.log(.0007)
def dump(f,d):
    p=ROOT/f
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(d,allow_nan=False)); t.replace(p)
def table(f,rows):
    with (ROOT/f).open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def pool(fn,keys,workers=4):
    start=time.perf_counter()
    with ProcessPoolExecutor(workers,initializer=setup_worker) as p:
        jobs=[p.submit(fn,k) for k in keys]
        for j,f in enumerate(as_completed(jobs),1):
            f.result()
            if j==1 or j%12==0 or j==len(keys):print(j,len(keys),round(time.perf_counter()-start,1),flush=True)
def train(key):
    r,a=key
    cp,dist,old=config(r,a)
    rng=np.random.default_rng([70311,r,a])
    d=[]
    for i in range(48):
        x=rng.integers(256,size=128)
        d.extend(dist(s.transmit(x,r,cp,rng))[np.arange(128),x])
    cuts={str(q):float(np.quantile(d,q/100)) for q in QS}
    assert cuts['97']==old['agp']
    cuts['fixed']=FIX;cuts['full']=None
    rows=[]
    for i in range(50000,50006):
        code,cfg,x,w=sample(r,a,i)
        cache={}
        for q,t in cuts.items():
            gam,p,_,_=fast.inner(w,(cp,dist,{'agp':t}),'full' if t is None else 'agp',None,cache)
            ix=np.arange(2048)
            row=dict(q=q,ser=float(np.mean(gam.argmax(1)!=x)),bits=float(8+np.log2(np.maximum(gam[ix,x],1.e-12)).mean()),k=float((p>0).sum()/2048),omit=int((p[ix,x]==0).sum()))
            if q=='97':
                y,ok,it,ext=fast.decode(code,gam,20)
                row['pass']=int(ok)
                if not ok:
                    prior=update(gam,ext,None,True)
                    h=cache['d'].reshape(2048,256)-np.log(prior)
                    h+=np.logaddexp.reduce(-h,axis=1,keepdims=True)
                    row['entropy']=float(np.mean((h*np.exp(-h)).sum(1)))
                    row['retry']=h[ix,x].tolist()
            rows.append(row)
    dump('cal/%d-%d.json'%key,dict(r=r,a=a,cuts=cuts,rows=rows))
if __name__=='__main__':
    (ROOT/'cal').mkdir(exist_ok=True)
    pool(train,GRID)
