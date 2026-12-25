"""Targeted implementation checks, independent of benchmark outcomes."""
import run as driver
import study as s
import numpy as np
from scipy.special import softmax
rng=np.random.default_rng(83522)
p=rng.dirichlet(np.ones(256),128)
q=rng.dirichlet(np.ones(256),128)
for w in [.25,.5,.75,1.]:
    np.testing.assert_allclose(driver.smooth(q,p,w),softmax(w*np.log(q)+(1-w)*np.log(p),axis=1))
    np.testing.assert_allclose(driver.smooth(q,None,w),softmax(w*np.log(q),axis=1))
config=s.setup(1.,100)
words=[s.transmit(rng.integers(256,size=s.N),100,config[0],rng)]
for m in ['full','gd64','agp']:
    gamma,prior,*_=s.inner(words,config,m,q)
    assert gamma.shape==(128,256)
    np.testing.assert_allclose(prior.sum(1),1.)
    if m=='full':
        np.testing.assert_allclose(prior,q)
    if m=='gd64':
        np.testing.assert_allclose(prior,np.stack([q[:,g::64].sum(1) for g in range(64)],axis=1))
    if m=='agp':
        metric = np.exp(-config[1](words[0]))*q
        metric /= metric.sum(1,keepdims=True)
        expected = metric >= np.exp(-config[2]['agp'])
        expected[np.arange(128),metric.argmax(1)]=True
        np.testing.assert_array_equal(prior>0,expected)
        np.testing.assert_allclose((gamma*~expected).sum(1),.01*(~expected).any(1))
        dense=s.inner(words,(config[0],config[1],{'agp':np.inf}),m,q)[0]
        np.testing.assert_allclose(dense,s.inner(words,config,'full',q)[0],atol=1e-10)
print('Damping, priors, AGP mask, tail mass and dense limit passed.')
