"""Serial crossover on matched pilot inputs, comparing simulation cost and endpoints."""
import csv
from time import perf_counter as clock
from . import ROOT
from .run import family, sample, init
import posterior_run as independent


def separate(a,i,inputs):
    code,cfg,x,w=inputs
    independent.code=code
    independent.models={a:cfg}
    return {name: (rd,it,err,ok,first,nfirst)
            for name,seconds,rd,it,err,ok,first,nfirst in
            (independent.decode(m,a,x,w) for m in range(4))}


def shared(inputs):
    result={}
    for mode in ('full','agp'):
        for name,h in family(inputs,mode).items():
            result[name]=(len(h),sum(r['iterations'] for r in h),h[-1]['errors'],
                          h[-1]['parity'],h[0]['errors'],h[0]['iterations'])
    return result


if __name__=='__main__':
    init()
    with (ROOT/'validation.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['design','alpha','index','first','separate_s','shared_s','matched'])
        for j,(name,a,i) in enumerate([('low',60,0),('low',100,5),('fig14',90,1),
                ('fig14',110,3),('waterfall',105,0),('waterfall',110,2),
                ('waterfall',115,0),('waterfall',120,2)]):
            inputs=sample((name,a,i))
            results={}; times={}
            order=['shared','separate'] if j%2 else ['separate','shared']
            for version in order:
                t=clock()
                results[version]=shared(inputs) if version=='shared' else separate(a,i,inputs)
                times[version]=clock()-t
            assert results['shared']==results['separate'],(name,a,i,results)
            row=[name,a/100,i,order[0],times['separate'],times['shared'],4]
            w.writerow(row);f.flush();print(row,flush=True)
