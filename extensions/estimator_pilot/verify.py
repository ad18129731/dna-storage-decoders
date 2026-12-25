"""Independent NumPy objective, gradient and optimality checks on held-out words."""
import csv
import numpy as np
from .models import CELLS, ROOT, design, inputs, solve, s, TOL, distance


def objective(q,A,C,sub,pilot,method):
    p=A@q@sub
    m=C.sum(axis=1,keepdims=True)
    if method=='ML':
        positive=C>0
        value=-np.sum(C[positive]*np.log(p[positive]))
        grad=np.divide(-C,p,out=np.zeros_like(p),where=positive)
    else:
        residual=p-C/m
        value=.5*np.sum(m*residual**2/pilot)
        grad=m*residual/pilot
        # On the zero-sum subspace the diagonal weighting has exactly
        # the same quadratic form as the singular multinomial precision.
        for j in range(0,len(p),60):
            cov=np.diag(pilot[j])-np.outer(pilot[j],pilot[j])
            np.testing.assert_allclose(residual[j]@np.linalg.pinv(cov)@residual[j],
                                       (residual[j]**2/pilot[j]).sum(),atol=1e-11)
    gradient=A.T@grad@sub.T
    gap=((q*gradient).sum(axis=1)-gradient.min(axis=1)).sum()/C.sum()
    return value,gap


def verify():
    records=[]
    for r,a in CELLS:
        model=design(r,a)
        rng=np.random.default_rng([191075,r,a])
        for j in range(2):
            x=rng.integers(256,size=128)
            y=s.transmit(x,r,model[0],rng)
            for m in ('ML','GLS'):
                args=inputs(y,model,m)
                A,C,sub,pilot=args
                np.testing.assert_allclose(A.sum(1),1,atol=1e-12)
                assert C.sum()==sum(map(len,y))
                q,n,stats=solve(args,m)
                value,gap=objective(q,*args,m)
                np.testing.assert_allclose(value,stats[1],atol=1e-8,rtol=1e-12)
                np.testing.assert_allclose(gap,stats[2],atol=1e-11,rtol=1e-10)
                assert -1e-10<=gap<=TOL
                # A separately solved tighter problem provides a lower
                # objective comparison without changing benchmark settings.
                q2,n2,vals=solve(args,m,tol=TOL/10,limit=6000)
                value2,gap2=objective(q2,*args,m)
                assert gap2<=TOL/10
                improvement=(value-value2)/C.sum()
                assert -gap2-1e-9<=improvement<=gap+1e-9
                records.append(dict(r=r,alpha=a/100,word=j,method=m,steps=n,
                       objective=value,gap=gap,tighter_gap=gap2,
                       objective_improvement_per_base=improvement))
    with (ROOT/'solver_checks.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader();w.writerows(records)
    print('Verified',len(records),'held-out fits. Largest gap',max(r['gap'] for r in records),
          'max reduction per base with 10x tighter stopping tolerance',
          max(r['objective_improvement_per_base'] for r in records))

if __name__=='__main__':verify()
