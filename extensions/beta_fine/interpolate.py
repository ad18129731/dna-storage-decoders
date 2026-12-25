"""Find the best observed settings and test interpolation with each interior depth withheld."""
import math
import sys
import json
import numpy as np
from collections import defaultdict
from .run import ROOT,METHODS,BETAS
from .analyze import read,write,exact


def units(x):
    return round(float(x)*1000)


def pick(rows):
    # Reliability is primary, elapsed time resolves ties.
    return min(rows,key=lambda d:(int(d['failures']),float(d['total_s'])))


def snap(b):
    # Resolve a midpoint in the direction of the previously proposed default.
    return min(BETAS,key=lambda k:(round(abs(k-b),8),abs(k-600)))


def estimate(r,winners):
    lo=max(u for u in winners if u<=r)
    hi=min(u for u in winners if u>=r)
    b=winners[lo] if lo==hi else winners[lo]+(winners[hi]-winners[lo])*(r-lo)/(hi-lo)
    return lo,hi,b,snap(b)


def tables():
    table=defaultdict(dict)
    for d in read('summary.csv'):
        if d['phase'] not in ('main','depths'):continue
        k=(int(d['r']),d['method'])
        table[k][units(d['beta'])]=d
    return table


def static_choice(table,depths,m):
    # Each training depth counts equally. Normalize time by the local time at beta 0.60.
    def losses(b):
        errs=[float(table[r,m][b]['bler']) for r in depths]
        ratios=[float(table[r,m][b]['total_s'])/float(table[r,m][600]['total_s']) for r in depths]
        return round(math.fsum(errs),12),math.fsum(ratios)
    return min(BETAS,key=losses)


def fit():
    tab=tables()
    depths=sorted({r for r,m in tab})
    assert depths[0]<100<depths[-1]
    winners=[]
    loo=[]
    grid=[]
    for m in METHODS:
        knots={}
        for r in depths:
            local=tab[r,m]
            assert sorted(local)==list(BETAS)
            best=pick(local.values())
            fastest=min(local.values(),key=lambda d:float(d['total_s']))
            lowest_work=min(local.values(),key=lambda d:float(d['mean_iterations']))
            tied=[b/1000 for b,d in local.items() if d['failures']==best['failures']]
            knots[r]=units(best['beta'])
            winners.append(dict(r=r,method=m,n=best['n'],selected=best['beta'],
                                tied_minimum='|'.join(f'{b:.3f}' for b in tied),
                                failures=best['failures'],bler=best['bler'],seconds=best['total_s'],
                                fastest=fastest['beta'],fastest_s=fastest['total_s'],
                                fewest_iterations=lowest_work['beta'],
                                all_failed=int(int(best['failures'])==int(best['n']))))
        constant=static_choice(tab,depths,m)
        for r in range(min(depths),max(depths)+1):
            lo,hi,p,choice=estimate(r,knots)
            grid.append(dict(method=m,r=r,left=lo,right=hi,interpolated=p/1000,
                             recommended_grid_value=choice/1000,fitted_constant=constant/1000))
        for r in depths[1:-1]:
            training={x:v for x,v in knots.items() if x!=r}
            lo,hi,p,choice=estimate(r,training)
            fixed=static_choice(tab,sorted(training),m)
            candidates={'interpolation':choice,'trained_constant':fixed,'fixed_060':600,'fixed_050':500}
            for policy,b in candidates.items():
                z=tab[r,m][b]
                best=tab[r,m][knots[r]]
                loo.append(dict(method=m,r=r,policy=policy,beta=b/1000,n=z['n'],left=lo,right=hi,
                                failures=z['failures'],bler=z['bler'],seconds=z['total_s'],
                                mean_s=z['mean_s'],mean_rounds=z['mean_rounds'],
                                best_at_r=knots[r]/1000,extra_failures=int(z['failures'])-int(best['failures']),
                                ratio_to_060=float(z['total_s'])/float(tab[r,m][600]['total_s'])))
    write('winners.csv',winners)
    write('interpolation.csv',grid)
    write('held_out.csv',loo)
    for x in winners:
        print(x['r'],x['method'],x['selected'],x['failures'],x['n'],'fastest',x['fastest'])
    return grid,loo


def score_held_out(loo):
    rows=[]
    for m in METHODS:
        for policy in ('interpolation','trained_constant','fixed_060','fixed_050'):
            xs=[z for z in loo if z['method']==m and z['policy']==policy]
            rows.append(dict(method=m,policy=policy,depths=len(xs),blocks=sum(int(x['n']) for x in xs),
                         failures=sum(int(x['failures']) for x in xs),
                         seconds=sum(float(x['seconds']) for x in xs),
                         mean_depth_bler=np.mean([float(x['bler']) for x in xs]),
                         mean_depth_time_ratio=np.mean([float(x['ratio_to_060']) for x in xs])))
    write('held_out_summary.csv',rows)


def sensitivity():
    for phase in ('main','depths'):
        data=defaultdict(dict)
        for z in read(phase+'/blocks.csv'):
            key=int(z['r']),z['method'],units(z['beta'])
            data[key][int(z['block'])]=z
        out=[]
        for r,m,b in sorted(data):
            grid=sorted(data[r,m,b])
            records=[data[r,m,b][i] for i in grid]
            arr=np.array([[float(data[r,m,v][i]['seconds']) for v in BETAS] for i in grid])
            seconds=arr[:,BETAS.index(b)]
            # Give every block one vote regardless of absolute runtime.
            ratios=seconds/np.median(arr,axis=1)
            rel=seconds/arr[:,BETAS.index(600)]
            out.append(dict(method=m,r=r,beta=b/1000,n=len(records),
                            median_ratio_vs_060=np.median(rel),mean_relative_time=np.mean(ratios),
                            mean_rank=1+np.mean((arr<seconds[:,None]).sum(1)),
                            total_seconds=seconds.sum(),mean_rounds=np.mean([int(z['rounds']) for z in records]),
                            mean_iterations=np.mean([int(z['iterations']) for z in records])))
        write(phase+'/timing_sensitivity.csv',out)


if __name__=='__main__':
    grid,loo=fit()
    score_held_out(loo)
    sensitivity()
