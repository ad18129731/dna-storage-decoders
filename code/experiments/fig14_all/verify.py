"""Verify the exported counts and replay one shared block per new depth independently."""
import csv
import math
from collections import Counter,defaultdict
from . import ROOT, METHODS, DEPTHS, PAPER, LOW, HIGH, TRIALS
from .depth import install, sample
from .analyze import read
from .low import base


def main():
    if not __debug__:
        raise RuntimeError('Enable validation')
    rows=read('blocks.csv')
    grid={(r,a) for r in DEPTHS for a in PAPER[r]}
    cells=grid|{(100,a) for a in LOW+HIGH}
    keys={}
    grouped=defaultdict(list)
    for b in rows:
        r,a,i,m=int(b['r']),round(100*float(b['alpha'])),int(b['index']),b['method']
        assert b['feedback']=='posterior' and int(b['matrix_seed'])==0
        assert int(b['published_grid'])==int((r,a) in grid)
        assert (r,a) in cells and 0<=i<100 and m in METHODS and (r,a,i,m) not in keys
        keys[r,a,i,m]=b
        grouped[r,a,m].append(b)
    assert len(keys)==len(cells)*TRIALS*4==23600
    for t in read('summary.csv'):
        subset=grouped[int(t['r']),round(100*float(t['alpha'])),t['method']]
        errors=sum(int(b['errors'])!=0 for b in subset)
        assert len(subset)==100 and errors==int(t['failures'])
        assert float(t['low95'])<=errors/100<=float(t['high95'])
        assert errors/100==float(t['bler'])
        assert sum(int(b['errors'])>0 and int(b['syndrome_zero']) for b in subset)==int(t['undetected'])
        assert math.isclose(math.fsum(float(b['seconds']) for b in subset),float(t['total_s']))
    print('Verified 23,600 outcomes and 236 method-by-condition rows.',flush=True)
    install()
    for r in DEPTHS[:-1]:
        a,i=PAPER[r][-1],0
        base.code,cfg,x,w=sample(r,a,i)
        base.models={a:cfg}
        for j,m in enumerate(METHODS):
            _,_,*observed = base.decode(j,a,x,w)
            expected=keys[r,a,i,m]
            assert observed==[int(expected[k]) for k in ('rounds','iterations','errors','syndrome_zero','first_errors','first_iterations')],(r,a,i,m)
        print('Independent endpoint check passed for all four methods',r,a,i,flush=True)


if __name__=='__main__': main()
