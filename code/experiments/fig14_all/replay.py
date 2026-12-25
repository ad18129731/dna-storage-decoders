"""Independently repeat the two low-alpha AGP failures and their damped controls."""
import json
from . import low
from .analyze import write
from .depth import sample, fast, np
from posterior_suite.run import update


def main():
    output=[]
    for a,i in [(30,86),(95,23)]:
        saved=json.loads(low.path((a,i)).read_text())
        code,cfg,x,words=sample(100,a,i)
        for m in ('AGP','D-AGP'):
            [expected]=[r for r in saved['rows'] if r[3]==m]
            previous=None
            prior=None
            it=0
            for rd in range(1,21):
                # Recompute all read-dependent quantities, without the cross-round cache.
                g,p,*_=fast.inner(words,cfg,'agp',prior,{})
                y,ok,n,ext=fast.decode(code,g)
                it+=n
                err=y!=x
                present=p[np.arange(len(x)),x]>0
                row=dict(alpha=a/100,index=i,method=m,round=rd,iterations=n,parity=int(ok),
                         errors=int(err.sum()),true_symbol_exclusions=int((~present).sum()),
                         wrong_and_excluded=int((err & ~present).sum()),
                         reentered=int((present & ~previous).sum()) if previous is not None else 0,
                         mean_candidates=float((p>0).sum(1).mean()))
                output.append(row)
                previous=present
                if ok: break
                prior=update(g,ext,prior,m=='D-AGP')
            assert [rd,it,row['errors'],row['parity']]==expected[5:9]
            print(a,i,m,'rounds',rd,'errors',row['errors'],flush=True)
    write('low_replays.csv',output)


if __name__=='__main__': main()
