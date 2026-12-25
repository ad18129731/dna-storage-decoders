"""NumPy LDPC reference with the same reduction order as the local native kernel."""
import numpy as np
from ldpc_gf256 import GF, ldpc_check


def normalize(rows):
    # Native code accumulates eight lanes and reduces them as a tree.
    lanes=rows.reshape(-1,32,8)
    s=np.zeros((len(lanes),8))
    for j in range(32):
        s+=lanes[:,j]
    s=s[:,:4]+s[:,4:]
    s=s[:,:2]+s[:,2:]
    total=s[:,0]+s[:,1]
    return rows*(1./total[:,None])


def transform(rows):
    """Unscaled forward or inverse Walsh-Hadamard transform."""
    x=np.array(rows,order='C',copy=True)
    for width in (1,2,4,8,16,32,64,128):
        pairs=x.reshape(-1,2,width)
        lo=pairs[:,0].copy()
        hi=pairs[:,1]
        pairs[:,0]=lo+hi
        pairs[:,1]=lo-hi
    return x


def decode(code, gamma, limit=20):
    """Independently compute variable/check updates on a degree-two code."""
    assert code['dv']==2
    n_edges=code['E']
    edges=code['chk_edges']
    slot=code['edge_slot']
    coeff=code['coef'].astype(int)
    symbols=np.arange(256)
    forward=GF['MUL'][coeff[:,None],symbols]
    backward=GF['MUL'][code['hinv'][:,None],symbols]
    assert np.array_equal(np.take_along_axis(forward,backward,axis=1),
                          np.broadcast_to(symbols,forward.shape))
    base=normalize(np.maximum(gamma,1e-12))
    incoming=np.full((n_edges,256),1/256.)
    for it in range(1,limit+1):
        incoming_pairs=incoming.reshape(-1,2,256)
        outgoing=base[:,None,:]*incoming_pairs[:,::-1,:]
        vc=normalize(outgoing.reshape(-1,256))
        trans=transform(np.take_along_axis(vc,backward,axis=1))
        padded=np.vstack((trans,np.ones((1,256))))
        node=padded[edges]
        pre=np.ones_like(node)
        suf=np.ones_like(node)
        pre[:,1:]=np.cumprod(node[:,:-1],axis=1)
        suf[:,:-1]=np.cumprod(node[:,:0:-1],axis=1)[:,::-1]
        others=(pre*suf).reshape(-1,256)[slot]
        back=transform(others)/256.
        checks=np.take_along_axis(back,forward,axis=1)
        incoming=normalize(np.maximum(checks,1e-13))
        hard=np.argmax(base*incoming[::2]*incoming[1::2],axis=1)
        ok=ldpc_check(code,hard)
        if ok:break
    return hard,ok,it,normalize(incoming[::2]*incoming[1::2])
