"""Check calibration, support, masks and symbol probabilities against Python APP."""
import csv
import json
import sys
import numpy as np
from app_calc import app_calc
from tune import keep
from .run import ROOT, design, install, sample, model, fast, METHODS


def check(phase):
    cells,betas=design(phase)
    prior_data=json.loads((ROOT.parent/'beta_sweep/stress_calibration.json').read_text())
    previous={(z['r'],z['a'],round(1000*z['beta'])):z for z in prior_data}
    rows=[]
    for r,a,_,_ in cells:
        _,physical,_,words=sample(r,a,93275)
        true=physical[0]
        for b in betas:
            cfg=model(phase,r,a,b)
            cp,score,cuts=cfg
            f=b/1000
            np.testing.assert_allclose([cp['p_ins'],cp['p_del']],np.array([f,1-f])*.057*a/100,rtol=0,atol=1e-15)
            np.testing.assert_array_equal(cp['p_sub'],true['p_sub'])
            assert (cp['Dmin'],cp['Dmax'])==(true['Dmin'],true['Dmax'])
            if (r,a,b) in previous:
                ref=previous[r,a,b]
                assert (cp['p_ins'],cp['p_del'],cuts['agp'])==(ref['pi'],ref['pd'],ref['q97'])
            d=score(words[0])
            np.testing.assert_allclose(np.exp(-d).sum(1),1.,atol=1e-12,rtol=0)
            for m in METHODS:
                mode='agp' if m=='D-AGP' else 'full'
                g,pi,*_=fast.inner(words[:1],cfg,mode)
                mask=keep(d,cuts['agp']) if mode=='agp' else np.ones_like(pi,dtype=bool)
                np.testing.assert_array_equal(mask,pi>0)
                prior=mask/mask.sum(axis=1,keepdims=True)
                ref=app_calc(words[0],fast.study.W41,prior,cp['p_ins'],cp['p_del'],
                             cp['Dmin'],cp['Dmax'],cp['p_sub'])
                if mode=='agp':
                    ref*=mask
                    ref/=ref.sum(axis=1,keepdims=True)
                    n=(~mask).sum(axis=1,keepdims=True)
                    ref=np.where(mask,ref*np.where(n>0,.99,1.),.01/np.maximum(n,1))
                np.testing.assert_allclose(g,ref,rtol=1e-7,atol=1e-8)
                rows.append(dict(r=r,alpha=a/100,beta=f,method=m,max_abs_error=abs(g-ref).max(),
                                 different_choices=int((g.argmax(1)!=ref.argmax(1)).sum())))
        print(r,len(rows),'checks',flush=True)
    with (ROOT/phase/'checks.csv').open('w',newline='') as stream:
        out=csv.DictWriter(stream,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    print(phase,len(rows),'max error',max(z['max_abs_error'] for z in rows),
          'argmax disagreements',sum(z['different_choices'] for z in rows))


if __name__=='__main__':
    install()
    for phase in sys.argv[1:]:check(phase)
