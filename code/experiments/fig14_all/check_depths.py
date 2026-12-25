"""Compare each specialized APP and pruned APP to NumPy with two prior choices."""
import csv
from . import ROOT, DEPTHS, PAPER
from .depth import install, fast, s, config, np
from tune import keep


def main():
    install()
    checks = []
    for r in DEPTHS:
        a = PAPER[r][-1]
        cfg=config(r,a)
        cp,distance,cuts=cfg
        rng=np.random.default_rng([678216,r,a])
        w=s.transmit(rng.integers(256,size=128),r,cp,rng)
        noisy = rng.exponential(size=(128,256))
        noisy /= noisy.sum(1,keepdims=True)
        for mode in ('full','agp'):
            for prior in (None,noisy):
                g,p,*_=fast.inner([w],cfg,mode,prior)
                u=np.full_like(p,1/256) if prior is None else prior.copy()
                if mode=='agp':
                    score=np.exp(-distance(w))*u
                    score/=score.sum(1,keepdims=True)
                    mask=score>=np.exp(-cuts['agp'])
                    mask[np.arange(128),score.argmax(1)]=True
                    u*=mask
                    u/=u.sum(1,keepdims=True)
                np.testing.assert_array_equal(u,p)
                ref=s.app_calc(w,s.W41,p,cp['p_ins'],cp['p_del'],cp['Dmin'],cp['Dmax'],cp['p_sub'])
                if mode=='agp':
                    ref*=mask
                    ref/=ref.sum(1,keepdims=True)
                    n=(~mask).sum(1,keepdims=True)
                    ref=np.where(mask,ref*np.where(n,.99,1.),.01/np.maximum(n,1))
                diff=float(np.abs(g-ref).max())
                wrong=int(np.sum(g.argmax(1)!=ref.argmax(1)))
                assert diff<1e-10 and not wrong
                checks.append([r,a/100,mode,'uniform' if prior is None else 'nonuniform',diff,wrong])
        print(r,'max deviation',max(t[-2] for t in checks[-4:]),flush=True)
    with (ROOT/'depth_checks.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['r','alpha','mode','prior','max_abs_error','map_disagreements'])
        writer.writerows(checks)


if __name__=='__main__': main()
