"""Independent dense equations and a matched-list screen on unused words."""
import csv
from time import perf_counter
from itertools import permutations
import numpy as np
from estimator_pilot.models import inputs
from estimator_pilot.calibrate import training_words
from .models import DIRECT, METHODS, ROOT, CELLS, design, compact, equations, solve
from .run import params,receiver
from .reference import weighted_fit


def write(name,rows):
    with (ROOT/name).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def check_linear(reads,model,cm,kind,p):
    A,C,_,P=inputs(reads,model,'GLS')
    depth=C.sum(1,keepdims=True)
    b=model[3].mean(0)
    W=depth/P if kind==DIRECT[0] else depth/(1-(P*P).sum(1,keepdims=True)+1e-8)
    # Raw weights to recover the equations in the proposal. Use an
    # augmented least squares solve, independent of the banded assembler.
    scale=.25 if kind==DIRECT[0] else .75
    raw_penalty=p['penalty']/scale
    dense=[]
    for k in range(4):
        sqrt_w=np.sqrt(W[:,k % W.shape[1]])
        X=np.vstack((sqrt_w[:,None]*A,np.sqrt(raw_penalty)*np.eye(128)))
        y=np.r_[sqrt_w*(C[:,k]/depth[:,0]-b[k]),np.zeros(128)]
        dense.append(np.linalg.lstsq(X,y,rcond=None)[0])
    ref=np.column_stack(dense)
    G,B=equations(reads,cm,kind)
    delta=solve(G,B,b,p['penalty'],raw=True)
    np.testing.assert_allclose(delta,ref,rtol=0,atol=1e-10)
    pred=solve(G,B,b,p['penalty'])
    plain=weighted_fit(A,C,b,p['penalty'],per_base=kind==DIRECT[0])
    np.testing.assert_allclose(pred,plain,rtol=0,atol=1e-10)
    assert (pred>=0).all() and np.isfinite(pred).all()
    np.testing.assert_allclose(pred.sum(1),1,atol=1e-12)
    return abs(delta-ref).max()


def screen():
    tests=[]
    detail=[]
    scores=[]
    for r,a in CELLS:
        model=design(r,a)
        cm=compact(r,a)
        par=params(r,a)
        fun={m:receiver(r,a,m,[])[0] for m in METHODS}
        for j,(x,y) in enumerate(training_words(model,r,a,427419,96)):
            if j<3:
                for m in DIRECT:
                    error=check_linear(y,model,cm,m,par[m])
                    tests.append(dict(r=r,alpha=a/100,word=j,method=m,max_abs_error=error))
            for m in list(permutations(METHODS))[j%24]:
                start=perf_counter()
                d=fun[m](y)
                elapsed=perf_counter()-start
                assert np.isfinite(d).all()
                np.testing.assert_allclose(np.exp(-d).sum(1),1,atol=1e-10)
                # Stable ordering keeps exactly K candidates including ties.
                order=np.argsort(d,axis=1,kind='stable')
                ranks=np.argmax(order==x[:,None],axis=1)+1
                detail.append(dict(r=r,alpha=a/100,method=m,word=j,time_s=elapsed,
                    mean_rank=ranks.mean(),mean_nll=d[np.arange(128),x].mean(),
                    missed_110=int((ranks>110).sum()),missed_150=int((ranks>150).sum())))
        print('Screen audit',r,a,'max error',max(t['max_abs_error'] for t in tests),flush=True)
    for r,a in [(r,a/100) for r,a in CELLS]+[('both','all')]:
        for m in METHODS:
            data=[x for x in detail if (a=='all' or (x['r']==r and x['alpha']==a)) and x['method']==m]
            scores.append(dict(r=r,alpha=a,method=m,words=len(data),positions=128*len(data),
                mean_ms=1000*np.mean([x['time_s'] for x in data]),
                mean_nll=np.mean([x['mean_nll'] for x in data]),
                mean_rank=np.mean([x['mean_rank'] for x in data]),
                miss_110=sum(x['missed_110'] for x in data)/(128*len(data)),
                miss_150=sum(x['missed_150'] for x in data)/(128*len(data))))
    write('solver_checks.csv',tests)
    write('screen_words.csv',detail)
    write('screen.csv',scores)


if __name__=='__main__':screen()
