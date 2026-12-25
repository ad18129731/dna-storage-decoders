"""Check proposal 1 and 4 on the first word of each matched block, first pass."""
import inspect
import numpy as np
import app_calc
from fig14_all.depth import sample, install, fast
from dagp_mechanism.drift import transmit_with_path
from study import W41, tables
from tune import neighborhood, statistics, keep
from .syndrome import CELLS, write


def expose():
    # Capture the original routine's last step in a single 128-position chunk.
    source=inspect.getsource(app_calc.app_calc)
    assert source.count('return APP')==1
    source=source.replace('return APP','return APP, Mx.reshape(r,n,4).transpose(1,0,2), M_d_phi, M_d_phi_back')
    ns={'np':np}
    exec(source,ns)
    return ns['app_calc']


def counts(ll, upper, mask):
    # Sum upper bounds on skipped weights from the right and exact weights
    # from the left. Stop when at least 99% of mass is certified retained.
    assert np.all(upper>=ll-1e-8)
    order=np.argsort(-np.where(mask,upper,-np.inf),axis=1,kind='stable')
    def ordered(arr):
        return np.take_along_axis(np.where(mask,arr,-np.inf),order,axis=1)
    known=np.logaddexp.accumulate(ordered(ll),axis=1)
    tail=np.logaddexp.accumulate(ordered(upper)[:,::-1],axis=1)[:,::-1]
    rest=np.column_stack([tail[:,1:],np.full(len(ll),-np.inf)])
    idx=np.argmax(rest<=known-np.log(99.),axis=1)
    assert np.all(rest[np.arange(len(ll)),idx]<=known[np.arange(len(ll)),idx]-np.log(99.))
    return idx+1


def tangent(e,theta):
    scale=(e*theta[:,None,:]).sum(2)
    assert scale.min()>0
    grad=(e/scale[:,:,None]).sum(1)
    # grad @ theta equals the number of reads, by homogeneity.
    return np.log(scale).sum(1,keepdims=True)-e.shape[1]+grad@W41.T


def assess(r,a,i,capture,bridge):
    code,cfg,x,words=sample(r,a,i)
    cp,score,cuts=cfg
    rng=np.random.default_rng([481203,a,i] if r==100 else [481203,a,i,r])
    rng.integers(256,size=1280)
    reads,truth=transmit_with_path(x[:128],r,cp,rng)
    assert all(np.array_equal(y,z) for y,z in zip(reads,words[0],strict=True))
    d=score(reads)
    mask=keep(d,cuts['agp'])
    prior=mask/mask.sum(1,keepdims=True)
    p,e,f,b=capture(reads,W41,prior,cp['p_ins'],cp['p_del'],cp['Dmin'],cp['Dmax'],cp['p_sub'])
    assert e.shape==(128,r,4) and np.all(e.max(2)>0)
    # Check screened output reconstruction against native AGP with its 1% tail.
    g,active,*_=fast.inner([reads],cfg,'agp')
    assert np.array_equal(active>0,mask)
    pkeep=p*mask
    pkeep/=pkeep.sum(1,keepdims=True)
    actual=g*mask
    actual/=actual.sum(1,keepdims=True)
    np.testing.assert_allclose(pkeep,actual,atol=2e-10,rtol=1e-7)
    e=e/e.max(2,keepdims=True)
    with np.errstate(divide='ignore'):
        ll=np.log(e@W41.T).sum(1)
    exact=np.exp(ll-ll.max(1,keepdims=True))
    np.testing.assert_allclose(exact/exact.sum(1,keepdims=True),p,atol=2e-10)
    # Convert shrinkage-corrected ridge into a positive input recipe.
    sub=cp['p_sub'].T
    mean=(W41@sub).mean(0)
    gram,rhs=statistics(reads,bridge,mean)
    inv=np.linalg.inv(gram+4*np.eye(128))
    gain=1-4*inv.diagonal()
    theta=(mean+(inv@rhs)/gain[:,None])@np.linalg.inv(sub)
    theta=np.maximum(theta,0)
    theta=.99*theta/theta.sum(1,keepdims=True)+.01/4
    u=tangent(e,theta)
    data=dict(r=r,alpha=a/100,index=i,positions=128,screen=int(mask.sum()))
    for label,active in [('screened',mask),('all',np.ones_like(mask))]:
        upper=u.copy()
        data[label+'_oracle']=int(counts(ll,ll,active).sum())
        for k in range(1,9):
            if k in (1,4,8):
                data[label+'_'+str(k)]=int(counts(ll,upper,active).sum())
            if k<8:
                # Each extra plane touches a smoothed version of the candidate
                # with the largest remaining upper bound. No truth is used.
                best=np.where(active,upper,-np.inf).argmax(1)
                anchor=.98*W41[best]+.02/4
                upper=np.minimum(upper,tangent(e,anchor))
    # True read offsets at all internal word boundaries. A distinct secondary
    # peak must be a nonadjacent local maximum with at least 10% posterior.
    joint=f[:,1:-1]*b[:,1:-1]
    joint/=joint.sum(2,keepdims=True)
    offset=truth[:,:-1]-cp['Dmin']
    top=np.argsort(-joint,axis=2,kind='stable')[:,:,:2]
    correct=top[:,:,0]==offset
    alternate=top[:,:,1]==offset
    mx=joint.max(2)
    left=np.pad(joint[:,:,:-1],((0,0),(0,0),(1,0)),constant_values=-1.)
    right=np.pad(joint[:,:,1:],((0,0),(0,0),(0,1)),constant_values=-1.)
    peak=(joint>=.1)&(joint>left)&(joint>=right)
    apart=abs(np.arange(joint.shape[2])-top[:,:,0,None])>=2
    secondary=np.any(peak&apart,axis=2)
    alt_far=alternate&(abs(top[:,:,0]-top[:,:,1])>=2)
    data.update(boundaries=int(offset.size),top1=int(correct.sum()),
                second=int(alternate.sum()),second_far=int(alt_far.sum()),
                distinct=int(secondary.sum()),uncertain=int((mx<.8).sum()))
    # Local uncertainty proxy at each position: the mean, across reads,
    # of 1 - max drift probability at the adjacent internal boundaries.
    boundary_risk=1-mx.mean(0)
    risk=np.r_[boundary_risk[0],.5*(boundary_risk[:-1]+boundary_risk[1:]),boundary_risk[-1]]
    high=np.argsort(-risk,kind='stable')[:32]
    omitted=~mask[np.arange(128),x[:128]]
    wrong=pkeep.argmax(1)!=x[:128]
    data.update(omitted=int(omitted.sum()),high_omitted=int(omitted[high].sum()),
                wrong=int(wrong.sum()),high_wrong=int(wrong[high].sum()))
    return data


def main():
    install()
    capture=expose()
    out=[]
    for r,a in CELLS:
        cp=sample(r,a,0)[1][0]
        bridge=neighborhood(tables(cp),1.)
        group=[assess(r,a,i,capture,bridge) for i in range(24)]
        out+=group
        total={k:sum(row[k] for row in group) for k in list(group[0])[3:]}
        print(r,a,'raw counts',total)
    write('evidence.csv',out)


if __name__=='__main__':main()
