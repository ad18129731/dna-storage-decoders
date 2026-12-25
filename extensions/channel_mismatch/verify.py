"""Compare native APP with the independent reference on held-out observations."""
import json
import numpy as np
from app_calc import app_calc
from fig14_all.depth import fast,install,sample
from tune import keep
from .run import ROOT, CELLS, PROFILES, METHODS, receiver, signature
from .analyze import write


def check_model(true,assumed,name):
    # Check probabilities independently of the implementation in models.py.
    lo,hi=true['Dmin'],true['Dmax']
    assert (lo,hi)==(assumed['Dmin'],assumed['Dmax'])
    scale={'low20':.8,'high20':1.2}.get(name,1.)
    expected=np.array([true['p_ins'],true['p_del']])*scale
    if name=='equal_indels':
        expected[:]=expected.mean()
    np.testing.assert_allclose([assumed['p_ins'],assumed['p_del']],expected,atol=1e-15,rtol=0)
    expected_sub=np.eye(4)+scale*(true['p_sub']-np.eye(4))
    if name=='symmetric_sub':
        expected_sub=np.full((4,4),true['p_s']/3)
        np.fill_diagonal(expected_sub,1-true['p_s'])
    np.testing.assert_allclose(assumed['p_sub'],expected_sub,atol=1e-15,rtol=0)


def verify():
    install()
    assert signature()==json.loads((ROOT/'protocol.json').read_text())
    rows=[]
    for r,a in CELLS:
        _,true_cfg,_,w=sample(r,a,93276)
        true=true_cfg[0]
        for name in PROFILES:
            cfg=receiver(r,a,name)
            cp,score,cuts=cfg
            check_model(true,cp,name)
            d=score(w[0])
            np.testing.assert_allclose(np.exp(-d).sum(axis=1),1.,atol=1e-12,rtol=0)
            for m in METHODS:
                mode='agp' if m=='D-AGP' else 'full'
                g,pi,*_=fast.inner(w[:1],cfg,mode)
                retained=keep(d,cuts['agp']) if mode=='agp' else np.ones_like(pi,dtype=bool)
                np.testing.assert_array_equal(retained,pi>0)
                prior=retained/retained.sum(axis=1,keepdims=True)
                ref=app_calc(w[0],fast.study.W41,prior,cp['p_ins'],cp['p_del'],
                             cp['Dmin'],cp['Dmax'],cp['p_sub'])
                if mode=='agp':
                    ref*=retained
                    ref/=ref.sum(axis=1,keepdims=True)
                    n=(~retained).sum(axis=1,keepdims=True)
                    ref=np.where(retained,ref*np.where(n>0,.99,1),.01/np.maximum(n,1))
                diff=abs(ref-g)
                np.testing.assert_allclose(ref,g,atol=1e-8,rtol=1e-7)
                rows.append(dict(reads=r,alpha=a/100,profile=name,method=m,
                                 max_abs_diff=float(diff.max()),disagreements=int(
                                 (g.argmax(1)!=ref.argmax(1)).sum())))
    write('checks.csv',rows)
    print('Independent APP checks:',len(rows),'max abs difference',max(x['max_abs_diff'] for x in rows),
          'argmax disagreements',sum(x['disagreements'] for x in rows))


if __name__=='__main__':verify()
