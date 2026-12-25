"""Independent parameter, scoring and APP checks for the original and additional receiver profiles."""
from . import stress
import json
import numpy as np
from app_calc import app_calc
from fig14_all.depth import fast, install, sample
from tune import keep
from .models import CELLS,BETAS,METHODS,BASE,ROOT,receiver,value
from .analyze import write


def main():
    install()
    old=json.loads((ROOT.parent/'channel_mismatch/protocol.json').read_text())
    pilot={(d['reads'],round(d['alpha']*100),d['profile']):d for d in old['models']}
    rows=[]
    stress.configure()
    for r,a in CELLS+((stress.DEPTH,stress.SCALE),):
        _,physical,_,words=sample(r,a,93273)
        true=physical[0]
        for b in (stress.LABELS if (r,a)==(stress.DEPTH,stress.SCALE) else BETAS):
            cfg=receiver(r,a,b)
            cp,score,cuts=cfg
            np.testing.assert_allclose([cp['p_ins'],cp['p_del']],
                np.array([value(b),1-value(b)])*.057*a/100,rtol=0,atol=1e-15)
            np.testing.assert_array_equal(cp['p_sub'],true['p_sub'])
            assert (cp['Dmin'],cp['Dmax'])==(true['Dmin'],true['Dmax'])
            if b=='matched':
                assert cuts['agp']==physical[2]['agp']
                np.testing.assert_array_equal(score(words[0]),physical[1](words[0]))
            if b in ('matched',BASE) and (r,a) in [(50,90),(100,130)]:
                ref=pilot[r,a,'matched' if b=='matched' else 'equal_indels']
                assert (cp['p_ins'],cp['p_del'],cuts['agp'])==(ref['p_ins'],ref['p_del'],ref['q97'])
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
                rows.append(dict(r=r,alpha=a/100,label=b,method=m,max_abs_error=abs(g-ref).max(),
                                 different_choices=int((g.argmax(1)!=ref.argmax(1)).sum())))
    write('checks.csv',rows)
    print('Reference checks',len(rows),'max error',max(z['max_abs_error'] for z in rows),
          'argmax disagreements',sum(z['different_choices'] for z in rows))


if __name__=='__main__':main()
