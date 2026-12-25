"""Verify the analysis package and the per-condition typeset data."""
from collections import defaultdict,Counter
from math import fsum,isclose
from analyze import read,D,M
import csv
from pathlib import Path

def check():
    assert __debug__
    rows=read('posterior.csv')
    groups=defaultdict(dict)
    for b in rows:
        key=(b['cohort'],int(b['r']),int(round(float(b['alpha'])*100)),int(b['index']))
        assert b['method'] not in groups[key]
        groups[key][b['method']]=b
    assert len(rows)==28112 and len(groups)==7608
    for k,b in groups.items():
        assert set(b)==({'D-AGP','D-APP'} if k[0]=='independent' else set(M))
    vals={(b['cohort'],b['method']):b for b in read('totals.csv')}
    for label,fail in [('grid',[55,22,620,72]),('main',[172,93,858,138]),('waterfall',[123,74,268,67]),('low100',[0,0,2,0])]:
        assert [int(vals[label,m]['failed']) for m in M]==fail
    assert [int(vals['independent',m]['failed']) for m in ('D-APP','D-AGP')]==[5,6]
    for row in read('stages.csv'):
        key='main',int(row['r']),int(round(float(row['alpha'])*100)),int(row['index'])
        raw=groups[key][row['method']]
        assert isclose(float(row['first_s'])+float(row['retry_s']),float(raw['seconds']))
    ref={(int(b['r']),round(100*float(b['alpha']))):float(b['paper_bler_approx']) for b in read('reference.csv')}
    seen=set()
    for line in (D.parent/'points.tex').read_text().splitlines():
        if '&' not in line:continue
        col=[x.strip() for x in line.rstrip('\\\\ ').split('&')]
        if col[0]:r=int(col[0])
        a=int(round(100*float(col[1])))
        assert (r,a) not in seen
        seen.add((r,a))
        if (r,a) in ref:assert col[2]==f'{100*ref[r,a]:.4g}'
        else:assert col[2]=='--'
        for j,m in enumerate(M):
            s=[groups['main',r,a,i][m] for i in range(100)]
            assert sum(int(x['errors'])>0 for x in s)==int(col[3+2*j])
            assert col[4+2*j]==format(fsum(float(x['seconds']) for x in s),'.1f')
    assert len(seen)==59 and len(ref)==46 and set(ref)<=seen
    old=read('original_summary.csv')
    for m,k in zip(('Full APP','D-APP','D-AGP'),(925,649,179)):
        entries=[b for b in old if b['method']==m and b['alpha']!='pooled']
        assert len(entries)==7 and sum(int(b['failures']) for b in entries)==k
        assert sum(int(b['blocks']) for b in entries)==1400
    checks=read('depth_checks.csv')
    assert len(checks)==24 and max(float(x['max_abs_error']) for x in checks)<1.6e-14
    assert all(int(x['map_disagreements'])==0 for x in checks)
    print('Verified 28,112 records, 7,608 distinct inputs, 236 method-point entries, 46 references and the archived totals.')
if __name__=='__main__':check()
