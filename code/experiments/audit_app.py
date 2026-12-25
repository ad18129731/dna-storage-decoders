"""Independent dense implementation of Kaneko & Shibata, Algorithm 1.
Run from this directory after sh build.sh. This checks Full APP only.
"""
import numpy as np
import fast, study
from experiment import transmit
from channel_sim import channel_params

def parameters(alpha):
    pi,pd,s=.017*alpha,.040*alpha,.043*alpha
    q=np.array([[1-s,s/2,0,s/2],[s/5,1-s,s/5,3*s/5],
                [0,s/2,1-s,s/2],[s/5,3*s/5,s/5,1-s]])
    lo,hi=-int(np.ceil(256*pd)),int(np.ceil(256*pi))
    cp=channel_params(1,alpha,128)
    assert (lo,hi,pi,pd)==tuple(cp[k] for k in ('Dmin','Dmax','p_ins','p_del'))
    np.testing.assert_allclose(cp['p_sub'],q.T,rtol=0,atol=1e-16)
    return cp,q,np.arange(lo,hi+1)

def dense(reads,theta,prior,alpha):
    cp,q,d=parameters(alpha)
    r,n=len(reads),len(prior)
    lens=np.array(list(map(len,reads)))
    step=d[None,:]-d[:,None]
    P=(step==1)*cp['p_ins']+(step==-1)*cp['p_del']
    P+=np.diag(1-P.sum(1))
    obs=np.full((r,n+d.max()+2),4,int)
    for t,y in enumerate(reads): obs[t,:len(y)]=y
    emission=np.vstack([q.T,np.zeros(4)])
    def phi(i):
        # Eq. 27, axes read, incoming drift, outgoing drift, base.
        j=i+d
        one=emission[obs[:,np.where(j<0,-1,j)]]
        two=one*emission[obs[:,np.where(j<0,-1,j+1)]]
        return P[None,:,:,None]*np.where(step[:,:,None]==-1,1.,
            np.where(step[:,:,None]==0,one[:,:,None,:],two[:,:,None,:]))
    def norm(x):
        assert np.isfinite(x).all() and np.all(x.sum(1)>0)
        return x/x.sum(1,keepdims=True)
    def other(mx,i):
        # Explicit leave-one-out in log space, including exact zeros.
        a=norm(mx)@theta.T
        logs=np.log(np.where(a>0,a,1.))
        z=logs.sum(0)-logs+np.log(prior[i])
        z[(a==0).sum(0)-(a==0)>0]=-np.inf
        return norm(np.exp(z-z.max(1,keepdims=True))@theta)
    f=[np.tile((d==0).astype(float),(r,1))]
    b=[None]*n+[(lens[:,None]-n==d).astype(float)]
    for i in range(n):
        h=phi(i)
        u=other(np.einsum('tabx,ta->tx',h,f[i]),i)
        f.append(norm(np.einsum('tabx,ta,tx->tb',h,f[i],u)))
    for i in reversed(range(n)):
        h=phi(i)
        u=other(np.einsum('tabx,tb->tx',h,b[i+1]),i)
        b[i]=norm(np.einsum('tabx,tb,tx->ta',h,b[i+1],u))
    out=[]
    for i in range(n):
        x=np.einsum('tabx,ta,tb->tx',phi(i),f[i],b[i+1])
        with np.errstate(divide='ignore'):
            z=np.log(norm(x)@theta.T).sum(0)
        out.append(np.exp(z-z.max()))
    return norm(np.array(out))

def native(reads,p,c):
    return fast.app_calc(fast.pack([reads]),study.W41,p,c['p_ins'],c['p_del'],
                         c['Dmin'],c['Dmax'],c['p_sub'],output_table=study.W41)

if __name__=='__main__':
    rng=np.random.default_rng(0)
    recipes=np.eye(4)[(np.arange(256)[:,None]//[64,16,4,1])%4]
    theta=np.einsum('ijk,j->ik',recipes,np.array([1,2,4,8])/15)
    np.testing.assert_allclose(theta,study.W41,atol=1e-15,rtol=0)
    uniform=np.full((128,256),1/256)
    for alpha in [.6,.8,.9,1.,1.2]:
        cp,_,d=parameters(alpha)
        reads=transmit(rng.integers(256,size=128),100,cp,rng)
        drift=np.array(list(map(len,reads)))-128
        print(alpha,'reversed tails out of range',sum(~np.isin(-drift,d)))
        priors=[uniform]
        if alpha==1.:
            code=study.make_ldpc(2048,768,cache_dir='cache')
            x=study.ldpc_encode(code,rng.integers(256,size=1280))
            words=[transmit(row,100,cp,rng) for row in x.reshape(-1,128)]
            gamma=np.vstack([native(w,uniform,cp) for w in words])
            _,_,_,ext=fast.decode(code,gamma,1)
            reads=words[0]
            priors.append(ext[:128])
        for p in priors:
            ref=dense(reads,theta,p,alpha)
            got=native(reads,p,cp)
            print('max difference',abs(got-ref).max(),'MAP mismatches',sum(got.argmax(1)!=ref.argmax(1)))
            np.testing.assert_allclose(got,ref,atol=1e-10,rtol=0)
            np.testing.assert_array_equal(got.argmax(1),ref.argmax(1))
            if p is uniform: first=got
            else: print('Ignoring prior changes MAP at',sum(first.argmax(1)!=got.argmax(1)),'positions, max delta',abs(first-got).max())
