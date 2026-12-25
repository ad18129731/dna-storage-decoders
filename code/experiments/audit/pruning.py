import numpy as np, study as s, fast
from experiment import tables
from tune import keep
rng=np.random.default_rng(4817)
code=s.make_ldpc(2048,768,2,0,'cache')
for a in [1.05,1.20,1.35]:
    cfg=s.setup(a,100)
    cp,dist,cuts=cfg
    assert all((w>=0).all() and np.allclose(w.sum(0),1) for _,_,w in tables(cp).values())
    x=s.ldpc_encode(code,rng.integers(256,size=1280))
    words=[s.transmit(row,100,cp,rng) for row in x.reshape(16,128)]
    cache={}
    g,p,*_=fast.inner(words,cfg,'agp',None,cache)
    y,ok,it,e=fast.decode(code,g)
    for label,fb in [('none',None),('ext',e),('post',np.maximum(g,1e-12)*e)]:
        if fb is not None:fb=fb/fb.sum(1,keepdims=True)
        a1,p1,*_=fast.inner(words,cfg,'agp',fb,cache)
        a2,p2,*_=fast.inner(words,cfg,'agp',fb,{})
        assert np.array_equal(a1,a2) and np.array_equal(p1,p2)
        # Independently reconstruct candidate masks in ordinary probability space.
        d=np.vstack([dist(w) for w in words])
        weights=np.exp(-d)
        if fb is not None:weights*=fb
        weights/=weights.sum(1,keepdims=True)
        want=weights>=np.exp(-cuts['agp'])
        want[np.arange(len(weights)),weights.argmax(1)]=True
        assert np.array_equal(want,p1>0)
        assert np.allclose((a1*~want).sum(1),np.where(want.all(1),0,.01))
        # Compute a whole word with the independent NumPy implementation and apply the tail separately.
        probs=s.app_calc(words[0],s.W41,p1[:128],cp['p_ins'],cp['p_del'],cp['Dmin'],cp['Dmax'],cp['p_sub'])
        mask=want[:128]
        probs*=mask;probs/=probs.sum(1,keepdims=True)
        cnt=(~mask).sum(1,keepdims=True)
        probs=np.where(mask,probs*np.where(cnt,.99,1),.01/np.maximum(cnt,1))
        print(a,label,'avg candidates',want.sum(1).mean(),'max diff',abs(probs-a1[:128]).max(),flush=True)
        np.testing.assert_allclose(probs,a1[:128],atol=1e-10,rtol=0)
