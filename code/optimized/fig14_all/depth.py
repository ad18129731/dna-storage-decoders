"""Worker-local adapters for the two read-depth dependent parts of fast.py."""
import ctypes as ct
from functools import lru_cache
from . import ROOT, DEPTHS
from posterior_suite.run import fast, s, np, code_for


def pack(words):
    r = len(words[0])
    if r not in DEPTHS:
        raise ValueError(r)
    y = np.zeros((len(words),r,160),np.int32)
    lens = np.empty((len(words),r),np.int32)
    for i,word in enumerate(words):
        assert len(word)==r
        for j,read in enumerate(word):
            lens[i,j]=len(read)
            y[i,j,:len(read)] = read
    return y,lens


@lru_cache(None)
def kernel(r):
    if r == 100:
        return fast.lib.app
    if r not in DEPTHS: raise ValueError(r)
    lib = ct.CDLL(str(ROOT/f'kernels{r}.so'))
    lib.app_depth.argtypes = []
    lib.app_depth.restype = ct.c_int
    if lib.app_depth() != r: raise RuntimeError('Kernel depth mismatch')
    lib.app.argtypes = fast.lib.app.argtypes
    lib.app.restype = None
    return lib.app


def app_calc(reads,table,p,pi,pd,lo,hi,sub,output_table=None,output_mask=None):
    y,lens = reads
    r=len(lens)
    if (y.shape!=(r,160) or lens.shape!=(r,) or y.dtype!=np.int32 or lens.dtype!=np.int32
        or not y.flags.c_contiguous or not lens.flags.c_contiguous):
        raise ValueError('Unexpected packed reads')
    p=np.ascontiguousarray(p,np.float64)
    sub=np.ascontiguousarray(sub,np.float64)
    assert table is s.W41 and table is output_table and p.shape==(128,256) and sub.shape==(4,4)
    assert 0<hi-lo<=29 and lo<0<hi and np.all((lens>=128+lo)&(lens<=128+hi))
    result=np.zeros_like(p)
    kernel(r)(y.ctypes.data,lens.ctypes.data,table.ctypes.data,p.ctypes.data,sub.ctypes.data,
              lo,hi,pi,pd,result.ctypes.data)
    return result


def install():
    if not __debug__: raise RuntimeError('Enable input validation')
    # The worker is isolated with spawn. Preserve fast.inner, fast.decode, and the LDPC library.
    fast.pack = pack
    fast.app_calc = app_calc


@lru_cache(None)
def config(r,a):
    return s.setup(a/100,r)


def sample(r,a,i):
    code = code_for(0)
    cfg = config(r,a)
    rng = np.random.default_rng([481203,a,i] if r==100 else [481203,a,i,r])
    sent = s.ldpc_encode(code,rng.integers(256,size=1280))
    assert s.ldpc_check(code,sent)
    words = [s.transmit(x,r,cfg[0],rng) for x in sent.reshape(16,128)]
    return code,cfg,sent,words
