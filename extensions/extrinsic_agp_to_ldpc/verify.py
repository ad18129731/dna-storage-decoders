"""Numerical checks for the extrinsic-only recurrence and the LDPC return value."""
import argparse
import numpy as np
from ldpc_gf256 import ldpc_decode as python_ldpc
from .analyze import write
from .ordered_reference import decode as ordered_ldpc
from .decoder import agp_probabilities, decode_ldpc, combine, damp_extrinsic
from .run import sample


def softmax(logp):
    w=np.exp(logp-logp.max(axis=1,keepdims=True))
    return w/w.sum(axis=1,keepdims=True)


def check_update():
    rng=np.random.default_rng(97243)
    out=[]
    for case in ('uniform','constant','changing'):
        log_q=rng.normal(size=(128,256))*3
        q=softmax(log_q)
        f=None
        past=[]
        g=q.copy()
        fixed=softmax(rng.normal(size=q.shape)*4)
        for t in range(1,21):
            # Independently expand the geometric recurrence as a weighted sum of logs.
            target=softmax(log_q+sum(.5**j*np.log(e) for j,e in enumerate(past[::-1],1)))
            np.testing.assert_allclose(g,target,rtol=1e-11,atol=2e-14)
            if case=='uniform':
                np.testing.assert_allclose(g,q,rtol=2e-14,atol=2e-15)
            if case=='constant':
                expected=softmax(log_q+(1-.5**(t-1))*np.log(fixed))
                np.testing.assert_allclose(g,expected,rtol=1e-11,atol=2e-14)
            out.append(dict(case=case,step=t,max_diff=float(abs(g-target).max()),
                            max_change_from_agp=float(abs(g-q).max())))
            if t==20:break
            if case=='uniform':e=np.full_like(q,1/256)
            elif case=='constant':e=fixed
            else:e=softmax(rng.normal(size=q.shape)*4)
            past.append(e)
            f=damp_extrinsic(f,e)
            g=combine(q,f)
    write('update_checks.csv',out)
    print('Max absolute update error',max(r['max_diff'] for r in out))
    print('Max difference from fixed evidence with uniform messages',
          max(r['max_change_from_agp'] for r in out if r['case']=='uniform'))


def check_ldpc():
    checks=[]
    for r,a,i in [(50,85,0),(100,18,3)]:
        code,cfg,x,words=sample(r,a,i)
        q=agp_probabilities(words,cfg[1])
        g=q
        f=None
        for j in (1,2):
            # Compare the code's extrinsic result with the dense NumPy implementation
            # at the same input. Also check the hard decision from prior times extrinsic.
            y,ok,n,e=decode_ldpc(code,g,20)
            yr,okr,nr,er=python_ldpc(code,g,max_iter=20)
            np.testing.assert_array_equal(y,yr)
            assert (ok,n)==(okr,nr)
            # Preserve the original dense comparison. Report any disagreement
            # independently from the strict matched-operation check.
            dense_match=np.allclose(e,er,rtol=2e-6,atol=1e-9)
            yo,oko,no,eo=ordered_ldpc(code,g,20)
            assert (ok,n)==(oko,no)
            np.testing.assert_array_equal(y,yo)
            np.testing.assert_array_equal(e,eo)
            assert np.isfinite(e).all() and e.min()>0
            np.testing.assert_allclose(e.sum(1),1,atol=1e-12,rtol=0)
            np.testing.assert_array_equal(y,(np.maximum(g,1e-12)*e).argmax(1))
            checks.append(dict(r=r,alpha=a/100,index=i,step=j,iterations=n,
                errors=int((y!=x).sum()),native_vs_reference=float(abs(e-er).max()),
                dense_tolerance_pass=bool(dense_match),
                native_vs_ordered=float(abs(e-eo).max()),
                decisions_match=True,parity=int(ok)))
            if ok:break
            f=damp_extrinsic(f,e)
            g=combine(q,f)
    write('ldpc_checks.csv',checks)
    print('Independent LDPC checks',checks)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--ldpc',action='store_true')
    args=parser.parse_args()
    check_update()
    if args.ldpc:check_ldpc()
