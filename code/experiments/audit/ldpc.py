"""Independent finite-field arithmetic, generator checks and direct sum-product oracle."""
import ctypes as ct, tempfile
from pathlib import Path
import numpy as np
from collections import Counter
import ldpc_gf256 as l, fast
def mul(x,y):
    # Polynomial multiply and long division, no logarithm tables
    raw=0
    for b in range(8):
        if y>>b&1:raw ^= x<<b
    for b in range(14,7,-1):
        if raw>>b&1:raw ^= 0x11d<<(b-8)
    return raw
q=np.arange(256)
T=np.array([[mul(i,j) for j in q] for i in q],dtype=np.int32)
np.testing.assert_array_equal(l.GF['MUL'],T)
np.testing.assert_array_equal(l.gf_mul(q[:,None],q),T)
assert np.all(T[q[1:],l.GF['INV'][1:]]==1)
print('65536 products, 255 inverses OK')
def syndrome(c,y):
    out=np.zeros(768,dtype=np.int32)
    np.bitwise_xor.at(out,c['edge_chk'],T[c['coef'],y[c['edge_var']]])
    return out
def check_code(c,rng):
    v,h,k=c['edge_var'],c['edge_chk'],c['coef']
    assert len(set(zip(v,h)))==4096 and np.all((k>0)&(k<256))
    assert np.all(np.bincount(v)==2) and Counter(np.bincount(h))=={5:512,6:256}
    assert c['rank']==768 and c['K']==1280
    # Independently test invertibility of the full parity submatrix by triangularization.
    H=np.zeros((768,2048),np.int32);H[h,v]=k
    A=H[:,c['piv']].copy()
    inv=(T==1).argmax(1)
    for j in range(768):
        r=np.flatnonzero(A[j:,j])[0]+j
        A[[r,j]]=A[[j,r]]
        I=np.flatnonzero(A[j+1:,j])+j+1
        if len(I):A[I,j:]^=T[T[A[I,j],inv[A[j,j]]][:,None],A[j,j:]]
    assert np.all(np.diag(A)) and not np.any(np.tril(A,-1))
    G=np.zeros((2048,1280),np.int32)
    G[c['piv']]=c['P']; G[c['nonpiv'],np.arange(1280)]=1
    for row in H:
        J=np.flatnonzero(row)
        assert not np.bitwise_xor.reduce(T[row[J,None],G[J]],axis=0).any()
    for _ in range(12):
        info=rng.integers(256,size=1280)
        y=l.ldpc_encode(c,info)
        assert np.array_equal(y[c['nonpiv']],info)
        assert not syndrome(c,y).any() and l.ldpc_check(c,y)
        y[rng.integers(2048)]^=rng.integers(1,256)
        assert np.count_nonzero(syndrome(c,y))==2 and not l.ldpc_check(c,y)
    pairs=Counter(tuple(sorted(row)) for row in h.reshape(-1,2))
    print('seed',int(c['seed']),'rank 768, H G = 0 for all 1280 columns, 12 encodes and mutations OK. Four-cycles',sum(x*(x-1)//2 for x in pairs.values()))
lib=ct.CDLL(str(Path(__file__).resolve().with_name('direct.so')))
lib.direct.argtypes=[ct.c_void_p]*5+[ct.c_int]*2
lib.direct.restype=None
def norm(p):return p/p.sum(1,keepdims=True)
def audit_bp(c,g,limit):
    v,h,k=[np.ascontiguousarray(c[name],np.int32) for name in ('edge_var','edge_chk','coef')]
    # Derive incoming edges from graph, independent of native e^1 and native padding.
    edges=np.argsort(v,kind='stable').reshape(-1,2)
    other=np.empty(len(v),int);other[edges]=edges[:,::-1]
    cv=np.full((4096,256),1/256)
    inp=norm(np.maximum(g,1e-12))
    for it in range(1,limit+1):
        vc=norm(inp[v]*cv[other])
        lib.direct(*(a.ctypes.data for a in [v,h,k,vc,cv]),4096,768)
        assert cv.min()>=0 and abs(cv.sum(1)-1).max()<1e-11
        cv=norm(np.maximum(cv,1e-13))
        ext=norm(cv[edges[:,0]]*cv[edges[:,1]])
        post=norm(inp*ext)
        gt=post.argmax(1)
        valid=not syndrome(c,gt).any()
        y,ok,n,e=fast.decode(c,g,it)
        err=np.abs(e-ext).max()
        diff=np.abs(norm(inp*e)-post).max()
        print('direct vs native iteration',it,'ext/post max',f'{err:.3g}',f'{diff:.3g}','decisions differing',sum(y!=gt),'parity',valid)
        assert n==it and valid==ok and np.array_equal(gt,y)
        assert err<1e-9 and diff<1e-9
        if valid:break
    y,ok,n,e=l.ldpc_decode(c,g,it)
    assert n==it and ok==valid and np.array_equal(y,gt)
    assert np.max(abs(e-ext))<1e-9
    print('NumPy FFT-SPA vs direct final iteration OK')
for seed in (0,1):
    rng=np.random.default_rng(230013+seed)
    c=l.make_ldpc(2048,768,2,seed=seed,cache_dir='cache')
    with tempfile.TemporaryDirectory() as temp:
        fresh=l.make_ldpc(2048,768,2,seed=seed,cache_dir=temp)
        for name in fresh:np.testing.assert_array_equal(c[name],fresh[name])
    check_code(c,rng)
    # Dense, uneven soft evidence, including coefficient permutations and floor cases.
    g=norm(rng.gamma(.025,size=(2048,256)))
    audit_bp(c,g,3)
    sent=l.ldpc_encode(c,rng.integers(256,size=1280))
    for nbad in (0,80):
        recv=sent.copy()
        recv[:nbad]^=rng.integers(1,256,size=nbad,dtype=np.int32)
        g=np.full((2048,256),.05/255)
        g[np.arange(2048),recv]=.95
        y,ok,it,e=fast.decode(c,g)
        assert ok and np.array_equal(y,sent)
        if not nbad:assert it==1
        print('corruptions',nbad,'corrected in',it)
    # Replaying the first iteration with no new check information is not a posterior update.
    g=np.full((2048,256),1/256)
    g[23]=np.arange(1,257)/sum(range(1,257))
    y,ok,it,e=fast.decode(c,g,1)
    assert np.allclose(e,1/256) and not ok
    post=norm(g*e)
    assert np.allclose(post,g)
    print('single nonuniform input, all extrinsic rows uniform, posterior preserves that input')
