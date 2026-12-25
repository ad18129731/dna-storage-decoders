"""Check the damped update against log-domain arithmetic and a uniform-message identity."""
import numpy as np
from .decoder import combine, damp_posterior
from .analyze import write


def softmax(x):
    w=np.exp(x-x.max(axis=1,keepdims=True))
    return w/w.sum(axis=1,keepdims=True)


def check():
    rng=np.random.default_rng(718362)
    cases=[]
    for name in ['uniform','varying']:
        q=softmax(rng.uniform(-.35,.35,(128,256)) if name=='uniform'
                  else rng.normal(0,3,size=(128,256)))
        g=q.copy()
        prior=None
        log_prior=np.zeros_like(q)
        log_q=np.log(q)
        for step in range(1,21):
            target=softmax(log_q+log_prior)
            diff=float(np.max(abs(g-target)))
            np.testing.assert_allclose(g,target,atol=5e-14,rtol=1e-10)
            power_error=''
            if name=='uniform':
                assert g.min()>1e-12
                expected=softmax(log_q*(1+(step-1)/2))
                np.testing.assert_allclose(g,expected,atol=5e-14,rtol=1e-10)
                power_error=float(np.max(abs(g-expected)))
            cases.append(dict(case=name,round=step,log_domain_error=diff,
                              power_formula_error=power_error))
            if step==20:break
            e=np.full_like(q,1/256) if name=='uniform' else softmax(rng.normal(0,4,size=q.shape))
            prior=damp_posterior(g,e,prior,True)
            g=combine(q,prior)
            # The missing normalization of log_prior is a per-row constant.
            log_prior=.5*(log_prior+np.log(e)+np.log(np.maximum(target,1e-12)))
    write('update_checks.csv',cases)
    print('Maximum absolute difference',max(b['log_domain_error'] for b in cases))
    print('Uniform-message power error',max(b['power_formula_error'] for b in cases if b['case']=='uniform'))


if __name__=='__main__':check()
