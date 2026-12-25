from pathlib import Path
import ctypes as ct
import numpy as np
import study
from ldpc_gf256 import GF
lib=ct.CDLL(str(Path(__file__).resolve().with_name('kernels.so')))
ptr=ct.c_void_p
lib.app.argtypes=[ptr]*5+[ct.c_int]*2+[ct.c_double]*2+[ptr]
lib.app.restype=None

def pack(words):
    y=np.zeros((len(words),100,160),np.int32)
    lens=np.empty((len(words),100),np.int32)
    for i,w in enumerate(words):
        assert len(w)==100
        for j,read in enumerate(w):
            lens[i,j]=len(read)
            y[i,j,:len(read)]=read
    return y,lens

def app_calc(reads,table,p,pi,pd,lo,hi,sub,output_table=None,output_mask=None):
    y,lens=reads
    p=np.ascontiguousarray(p,np.float64)
    sub=np.ascontiguousarray(sub,np.float64)
    assert table is study.W41 and output_table is table and p.shape==(128,256)
    assert 0<hi-lo<=29 and lo<0<hi and np.all((lens>=128+lo)&(lens<=128+hi))
    result=np.zeros_like(p)
    lib.app(y.ctypes.data,lens.ctypes.data,table.ctypes.data,p.ctypes.data,sub.ctypes.data,
            lo,hi,pi,pd,result.ctypes.data)
    return result

lib.ldpc.argtypes=[ptr,ptr,ct.c_int,ptr,ptr,ptr,ct.c_int]
lib.ldpc.restype=ct.c_int
def decode(code,gamma,max_iter=20):
    if 'perm_native' not in code:
        assert code['N']==2048 and code['M']==768 and code['dv']==2
        assert np.array_equal(code['edge_var'],np.arange(4096)//2)
        assert 2<=code['dcmax']<=8
        code['perm_native']=np.ascontiguousarray(GF['MUL'][code['coef'][:,None],np.arange(256)],np.int32)
        code['edges_native']=np.ascontiguousarray(code['chk_edges'],np.int32)
    gamma=np.ascontiguousarray(gamma,np.float64)
    assert gamma.shape==(2048,256)
    guess=np.empty(2048,np.int32)
    ext=np.empty_like(gamma)
    n=lib.ldpc(gamma.ctypes.data,code['edges_native'].ctypes.data,code['dcmax'],code['perm_native'].ctypes.data,
               guess.ctypes.data,ext.ctypes.data,max_iter)
    return guess,study.ldpc_check(code,guess),n,ext

def inner(words,config,mode,feedback=None,cache=None):
    from time import perf_counter
    def logsumexp(x,axis,keepdims): return np.logaddexp.reduce(x,axis=axis,keepdims=keepdims)
    from tune import keep
    cp,distance,cuts=config
    start=perf_counter()
    if cache is None:
        cache={}
    if 'packed' not in cache:
        cache['packed']=pack(words)
    y,lens=cache['packed']
    prior=np.full((len(words),128,256),1/256) if feedback is None else feedback.reshape(-1,128,256)
    if mode=='agp':
        if 'd' not in cache:
            cache['d']=np.stack([distance(w) for w in words])
        d=cache['d']
        if feedback is not None:
            score=d-np.log(prior)
            d=score+logsumexp(-score,axis=2,keepdims=True)
        mask=keep(d.reshape(-1,256),cuts['agp']).reshape(d.shape)
        prior=prior*mask
        prior/=prior.sum(2,keepdims=True)
    elif mode!='full':
        raise ValueError(mode)
    middle=perf_counter()
    gamma=np.vstack([app_calc((u,l),study.W41,p,cp['p_ins'],cp['p_del'],cp['Dmin'],cp['Dmax'],
                          cp['p_sub'],output_table=study.W41) for u,l,p in zip(y,lens,prior)])
    prior=prior.reshape(-1,256)
    if mode=='agp':
        omitted=prior==0
        count=omitted.sum(1,keepdims=True)
        gamma=np.where(omitted,.01/np.maximum(1,count),gamma*np.where(count,.99,1.))
    end=perf_counter()
    assert np.isfinite(gamma).all() and np.allclose(gamma.sum(1),1) and (gamma>=0).all()
    return gamma,prior,middle-start,end-middle
