"""Fit score corrections, select lambda, then calibrate a disjoint 97% cutoff."""
import csv,json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from .models import (np,ROOT,DIRECT,PENALTIES,CELLS,compact,design,equations,
                     solve,distance,N,direct_scorer)
from estimator_pilot.calibrate import training_words
from estimator_pilot.models import ROOT as OLD
from posterior_suite.run import save


def cell(key):
    r,a=key
    model=design(r,a)
    compact_model=compact(r,a)
    _,b,recipes=compact_model
    training=list(training_words(model,r,a,845031,96))
    tuning=list(training_words(model,r,a,386591,96))
    calibration=list(training_words(model,r,a,70311,48))
    old=json.loads((OLD/f'calibration_{r}_{a}.json').read_text())
    params={m:old[m] for m in ('Ridge','GLS')}
    grid=[]
    for method in DIRECT:
        fits={v:[] for v in PENALTIES}
        for x,y in training:
            G,B=equations(y,compact_model,method)
            for v in PENALTIES:
                fits[v].append(solve(G,B,b,v)-b)
        truth=np.stack([recipes[x]-b for x,y in training])
        choices={}
        for v in PENALTIES:
            z=np.stack(fits[v])
            gain=(truth*z).sum(axis=(0,2))/(truth**2).sum(axis=(0,2))
            var=((z-gain[None,:,None]*truth)**2).mean(axis=(0,2))
            assert np.all(gain>0) and np.all(var>0)
            choices[v]=dict(gain=gain,variance=var)
        loss={v:[] for v in PENALTIES}
        for x,y in tuning:
            G,B=equations(y,compact_model,method)
            for v in PENALTIES:
                z=solve(G,B,b,v)
                d=distance(z,recipes,**choices[v])
                loss[v].append(d[np.arange(N),x])
        best=min(PENALTIES,key=lambda v:np.mean(loss[v]))
        for v in PENALTIES:
            grid.append(dict(r=r,alpha=a/100,method=method,penalty=v,
                             tuning_nll=float(np.mean(loss[v])),selected=int(v==best)))
        chosen=dict(penalty=best,**{k:v.tolist() for k,v in choices[best].items()})
        score=direct_scorer(compact_model,method,chosen)
        d=np.stack([score(y) for _,y in calibration])
        true=np.stack([row[np.arange(N),x] for row,(x,y) in zip(d,calibration)])
        cut=float(np.quantile(true,.97))
        params[method]=dict(**chosen,cut=cut,train_k=float((d<=cut).sum(2).mean()))
        print(key,method,'lambda',best,'NLL',round(float(np.mean(loss[best])),4),
              'mean list',round(params[method]['train_k'],1),flush=True)
    save(ROOT/f'params_{r}_{a}.json',params)
    return grid

if __name__=='__main__':
    with ProcessPoolExecutor(4,mp_context=get_context('spawn')) as pool:
        grid=[row for group in pool.map(cell,CELLS) for row in group]
    with (ROOT/'selection.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(grid[0]))
        writer.writeheader();writer.writerows(grid)
