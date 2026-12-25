import study as s, fast,numpy as np
rng=np.random.default_rng(321)
code=s.make_ldpc(2048,768,cache_dir='cache')
for alpha in [.6,.8,.9,1.]:
    model=s.setup(alpha,100)
    cp=model[0]
    words=[s.transmit(rng.integers(256,size=128),100,cp,rng)]
    for mode in ['full','agp']:
     g,p,*_=fast.inner(words,model,mode)
     h=s.app_calc(words[0],s.W41,p,cp['p_ins'],cp['p_del'],cp['Dmin'],cp['Dmax'],cp['p_sub'])
     if mode=='agp':
        n=(p==0).sum(1,keepdims=True)
        h[p==0]=0; h/=h.sum(1,keepdims=True)
        h=np.where(p==0,.01/np.maximum(n,1),np.where(n,.99,1)*h)
     print(alpha,mode,abs(g-h).max(),(g.argmax(1)!=h.argmax(1)).sum())
     np.testing.assert_allclose(g,h,atol=1e-10)
g=rng.random((2048,256))
x,_,_,e=fast.decode(code,g,3)
y,_,_,f=s.ldpc_decode(code,g,3)
print('ldpc',abs(e-f).max(),(x!=y).sum())
np.testing.assert_array_equal(x,y)
np.testing.assert_allclose(e,f,atol=1e-10)
