"""Summarize matched screening and block results at each scale and pooled."""
from pathlib import Path
import csv
from collections import defaultdict
from math import comb
import numpy as np

root=Path(__file__).resolve().parent
def rows(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))

groups=defaultdict(list)
for row in rows('screen.csv'):
    for scale in (row['alpha'],'all'):
        groups[scale,row['method']].append(row)
with (root/'screen_summary.csv').open('w') as f:
    out=csv.writer(f)
    out.writerow(['alpha100','method','words','mean_candidates','retention','top1','top16','top64','mean_rank','ms_per_word'])
    for (scale,method),g in sorted(groups.items()):
        n=128*len(g)
        out.writerow([scale,method,len(g),*[sum(int(r[k]) for r in g)/n for k in ('kept','correct_kept','top1','top16','top64','rank_sum')],1000*np.mean([float(r['seconds']) for r in g])])
groups=defaultdict(list)
for row in rows('blocks.csv'):
    for scale in (row['alpha'],'all'):
        groups[scale,row['method']].append(row)
with (root/'block_summary.csv').open('w') as f:
    out=csv.writer(f)
    out.writerow(['alpha100','method','blocks','failures','mean_seconds','mean_rounds','mean_iterations','mean_first_candidates','first_retention'])
    for (scale,method),g in sorted(groups.items()):
        n=len(g)
        out.writerow([scale,method,n,sum(int(r['errors'])!=0 for r in g),np.mean([float(r['seconds']) for r in g]),np.mean([int(r['rounds']) for r in g]),np.mean([int(r['iterations']) for r in g]),sum(int(r['first_kept']) for r in g)/(2048*n),sum(int(r['first_correct_kept']) for r in g)/(2048*n)])
with (root/'paired.csv').open('w') as f:
    out=csv.writer(f)
    out.writerow(['comparison','blocks','rescues_vs_ridge','losses_vs_ridge','mcnemar_p','alternative_over_ridge_time','ratio_low95','ratio_high95'])
    baseline={(r['alpha'],r['block']):r for r in groups['all','Ridge']}
    rng=np.random.default_rng(314159)
    for method in ('Weighted counts','Corrected weighted counts'):
        alternative={(r['alpha'],r['block']):r for r in groups['all',method]}
        assert baseline.keys()==alternative.keys()
        pairs=[(baseline[k],alternative[k]) for k in sorted(baseline)]
        rescue=sum(int(a['errors'])!=0 and int(b['errors'])==0 for a,b in pairs)
        loss=sum(int(a['errors'])==0 and int(b['errors'])!=0 for a,b in pairs)
        n=rescue+loss
        p=min(1,2*sum(comb(n,k) for k in range(min(rescue,loss)+1))/2**n)
        times=np.array([[float(a['seconds']),float(b['seconds'])] for a,b in pairs])
        ix=[np.array([i for i,(a,b) in enumerate(pairs) if a['alpha']==s]) for s in sorted({a['alpha'] for a,b in pairs})]
        sample=np.concatenate([rng.choice(i,size=(5000,len(i)),replace=True) for i in ix],axis=1)
        sums=times[sample].sum(axis=1)
        ratio=times[:,1].sum()/times[:,0].sum()
        low,high=np.quantile(sums[:,1]/sums[:,0],[.025,.975])
        out.writerow([method,len(pairs),rescue,loss,p,ratio,low,high])
