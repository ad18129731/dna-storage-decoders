"""Model replay with separately decoded random draws, exact toy and message tests."""
import numpy as np
import itertools, math
import study,fast
from audit_app import parameters,dense,native
from experiment import transmit,W41
from app_calc import app_calc

# Recreate every read from Table 2 and the per-symbol duplication/deletion process.
def independent(symbols,alpha,seed):
    cp,q,d=parameters(alpha)
    rng=np.random.default_rng(seed)
    recipes=np.zeros((256,4))
    for index in range(256):
        for j in range(4):
            recipes[index,(index//4**j)%4]+=2**(3-j)/15
    assert np.unique(recipes,axis=0).shape==(256,4)
    assert np.allclose(recipes,W41)
    synth=rng.random((100,128))
    events=rng.random((128,100))
    raw=[]; hits=[0,0]
    for t in range(100):
        z=[]
        for i,x in enumerate(symbols):
            b=np.searchsorted(recipes[x].cumsum(),synth[t,i],side='right')
            diff=len(z)-i
            hits[0]+=diff==d.min();hits[1]+=diff==d.max()
            u=events[i,t]
            if u<.04*alpha and diff>d[0]:continue
            z.append(b)
            if .04*alpha<=u<.057*alpha and diff<d[-1]:z.append(b)
        raw.append(z)
    out=[]
    for z in raw:
        out.append(np.array([np.searchsorted(q[b].cumsum(),u,side='right') for b,u in zip(z,rng.random(len(z)))]))
    return out,hits
r=np.random.default_rng(550)
hits=np.zeros(2); largest_effect=0.
for a in (.6,.8,.9,.95,1.,1.05,1.1,1.15,1.2,1.25,1.3,1.35):
    cp,_,d=parameters(a)
    seed=[378,round(100*a)]
    x=r.integers(256,size=128)
    got=transmit(x,100,cp,np.random.default_rng(seed))
    expected,h=independent(x,a,seed)
    hits+=h
    assert all(np.array_equal(u,v) for u,v in zip(got,expected))
    assert np.isin(np.array(list(map(len,got)))-128,d).all()
    if a>=1.05:
        p=np.full((128,256),1/256)
        y=native(got,p,cp)
        p[64]=1e-8;p[64,5]=1-255e-8
        z=native(got,p,cp)
        assert np.allclose(y[64],z[64],atol=1e-13,rtol=0)
        print(a,'change at same position',abs(y[64]-z[64]).max(),'other positions',abs(y-z).max())
        largest_effect=max(largest_effect,abs(y-z).max())
        if a in [1.05,1.15,1.35]:
            ref=dense(got,W41,p,a)
            print('nonuniform max difference',np.max(abs(z-ref)))
            np.testing.assert_allclose(z,ref,atol=1e-10,rtol=0)
print('1200 reads identical, lower/upper boundary visits',hits)
assert largest_effect>1e-8
assert (hits>0).all()
# Enumerate the joint likelihood on a tiny channel with exactly two symbols per word.
# Marginalize letters conditional on the recipe, enumerate drift changes and every recipe pair.
def exact(reads,theta,prior,pi,pd,lo,hi,sub):
    n=len(prior)
    def likelihood(y,seq):
        result=0.
        for path in itertools.product([-1,0,1],repeat=n):
            if sum(path)+n!=len(y):continue
            prob=1.; drift=0
            for i,step in enumerate(path):
                if not lo<=drift+step<=hi:
                    prob=0;break
                prob*={-1:pd,1:pi,0:1-pi*(drift<hi)-pd*(drift>lo)}[step]
                offset=i+drift
                obs=y[offset:offset+step+1]
                prob*=sum(theta[seq[i],b]*math.prod(sub[o,b] for o in obs) for b in range(4))
                drift+=step
            result+=prob
        return result
    marg=np.zeros_like(prior)
    for seq in itertools.product(range(len(theta)),repeat=n):
        prob=math.prod(prior[j,v] for j,v in enumerate(seq))*math.prod(likelihood(y,seq) for y in reads)
        for j,v in enumerate(seq):marg[j,v]+=prob
    return marg/marg.sum(1,keepdims=True)
theta=W41[[0,1,85,170]]
prior=np.ones((2,len(theta)))/len(theta)
cp,q,d=parameters(1.)
for obs in [[[0,1]],[[0],[1]],[[0,1],[0,1]],[[0],[1],[2,2]]]:
    args=obs,theta,prior,.017,.04,-1,1,q.T
    exact_result=exact(*args)
    approx=app_calc(*args)
    print('toy',obs,'max abs difference vs joint',abs(exact_result-approx).max())
    if len(obs)==1:np.testing.assert_allclose(exact_result,approx,atol=1e-12)
    if obs==[[0],[1]]:
        print('exact',exact_result,'segmented',approx)
        assert abs(exact_result-approx).max()>1e-4
