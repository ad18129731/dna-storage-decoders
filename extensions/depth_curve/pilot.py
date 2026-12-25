"""Four-round probe to locate useful error scales, excluded from all reported trials."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from .model import ROOT,install,sample,fast,cutoff
from posterior_suite.run import update
from cutoff_depth.select import csv

SCALES={30:(5,15,30,45,60,75),40:(20,40,60,75,85),125:(100,120,130,140,150),
        150:(110,130,145,155,165),175:(120,140,150,160,170),200:(120,140,155,165,175,185)}


def job(key):
    r,a=key
    code,cfg,x,w=sample(r,a,3000)
    result={'r':r,'a':a}
    for m in ('agp','full'):
        prior=None
        cache={}
        for j in range(4):
            pars=(cfg[0],cfg[1],{'agp':cutoff(r,a,97 if not j else 99.9)})
            g,p,_,_=fast.inner(w,pars,m,prior,cache)
            y,ok,n,e=fast.decode(code,g,20)
            if j==0:
                result[m+'_initial']=int((x!=y).sum())
                result[m+'_iterations']=n
            if ok:break
            prior=update(g,e,prior,True)
        result[m+'_rounds']=j+1
        result[m+'_last']=int((x!=y).sum())
    return result


if __name__=='__main__':
    keys=[(r,a) for r,aa in SCALES.items() for a in aa]
    with ProcessPoolExecutor(max_workers=5,mp_context=get_context('spawn'),initializer=install) as pool:
        with (ROOT/'pilot.csv').open('w',newline='') as out:
            for i,row in enumerate(pool.map(job,keys)):
                if not i:
                    writer=csv.DictWriter(out,fieldnames=row)
                    writer.writeheader()
                    print(' '.join(row))
                writer.writerow(row)
                out.flush()
                print(*row.values(),flush=True)
