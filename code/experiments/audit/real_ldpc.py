"""Compare a real failed first pass across the FFT and direct convolution."""
import ctypes as ct
from pathlib import Path
import numpy as np,study as s,fast
from channel_sim import channel_params
a,i=125,5
code=s.make_ldpc(2048,768,2,1,'cache')
rng=np.random.default_rng([7160453,a,i])
x=s.ldpc_encode(code,rng.integers(256,size=1280))
cp=channel_params(1,a/100,128)
words=[s.transmit(row,100,cp,rng) for row in x.reshape(-1,128)]
g,*_=fast.inner(words,(cp,None,None),'full')
direct=ct.CDLL(str(Path(__file__).resolve().with_name('direct.so'))).direct
direct.argtypes=[ct.c_void_p]*5+[ct.c_int]*2
direct.restype=None
v,h,k=[np.ascontiguousarray(code[name],np.int32) for name in ('edge_var','edge_chk','coef')]
edges=np.argsort(v,kind='stable').reshape(-1,2)
other=np.empty(len(v),int);other[edges]=edges[:,::-1]
def norm(p):return p/p.sum(1,keepdims=True)
inp=norm(np.maximum(g,1e-12))
cv=np.full((4096,256),1/256)
for it in range(1,21):
    vc=norm(inp[v]*cv[other])
    direct(*(a.ctypes.data for a in [v,h,k,vc,cv]),4096,768)
    assert cv.min()>=0 and abs(cv.sum(1)-1).max()<1e-11
    cv=norm(np.maximum(cv,1e-13))
    ext=norm(cv[edges[:,0]]*cv[edges[:,1]])
    post=norm(inp*ext)
    y,ok,n,e=fast.decode(code,g,it)
    gt=post.argmax(1)
    valid=s.ldpc_check(code,gt)
    print(it,np.max(abs(ext-e)),np.max(abs(post-norm(inp*e))),sum(y!=gt),sum(y!=x),flush=True)
    assert n==it and valid==ok
    if valid:break
