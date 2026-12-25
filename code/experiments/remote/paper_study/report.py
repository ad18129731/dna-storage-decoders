"""Regenerate tidy tables from complete paired trials only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest,beta

out = Path('results')
out.mkdir(exist_ok=True)
rows, rounds = [], []
for file in sorted(Path('data').glob('*/*/[0-9]*.json')):
    units = json.loads(file.read_text())
    meta = json.loads((file.parent/'manifest.json').read_text())
    assert sorted(r['method'] for r in units)==sorted(meta['methods'])
    assert len({tuple(r['seed']) for r in units})==1
    for r in units:
        history = r.pop('history',[])
        if history:
            assert len(history)==r['rounds'] and (history[-1]['errors']>0)==bool(r['failed'])
            assert np.isclose(r['total_s'],sum(r[k] for k in ('prep_s','app_s','ldpc_s')))
            for i,h in enumerate(history):
                rounds.append({k:r[k] for k in ['stage','depth','alpha','unit','method']}|dict(attempt=i+1,**h))
        rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(out/'trials.csv',index=False)
pd.DataFrame(rounds).to_csv(out/'rounds.csv',index=False)
summary = []
rng = np.random.default_rng(217)
for (stage,depth,alpha),cell in df.groupby(['stage','depth','alpha']):
    base = cell[cell.method=='full'].set_index('unit').sort_index()
    n = len(base)
    rates = [c for c in df if c.startswith('rate_')]
    for method,sample in cell.groupby('method'):
        d = sample.set_index('unit').sort_index()
        assert d.index.equals(base.index)
        seconds = d.total_s.to_numpy()
        ref = base.total_s.to_numpy()
        row = dict(stage=stage,depth=depth,alpha=alpha,method=method,units=n,
                   seconds=seconds.mean(),speedup=ref.sum()/seconds.sum(),
                   half_count=int((seconds<=ref*.5).sum()),prep_s=d.prep_s.mean(),app_s=d.app_s.mean(),
                   drift_k=d.drift_k.mean(),output_k=d.output_k.mean(),
                   miss_pct=100*d.excluded.sum()/d.n.sum(),ser_pct=100*d.raw_errors.sum()/d.n.sum(),
                   rate_s1=d['rate_1.0'].mean())
        if stage in ('screen','ablate'):
            # Exploratory maximization of the average over a fixed scale grid.
            row['grid_gmi']=max(0,d[rates].mean().max())
            row['grid_loss']=max(0,base[rates].mean().max())-row['grid_gmi']
        if n>=2:
            idx = rng.integers(n,size=(3000,n))
            ratios = ref[idx].sum(1)/seconds[idx].sum(1)
            row['speed_lo'],row['speed_hi'] = np.quantile(ratios,[.025,.975])
        if stage in ('pilot','coded'):
            failures = int(d.failed.sum())
            bad = int(((d.failed==1)&(base.failed==0)).sum())
            good = int(((d.failed==0)&(base.failed==1)).sum())
            ci = binomtest(failures,n).proportion_ci()
            row.update(ldpc_s=d.ldpc_s.mean(),iterations=d.iterations.mean(),retries=int((d['rounds']>1).sum()),
                       failures=failures,bler=failures/n,bler_lo=ci.low,bler_hi=ci.high,
                       added_failures=bad,avoided_failures=good,delta_bler=(bad-good)/n,
                       added_upper95=(1 if bad==n else beta.ppf(.95,bad+1,n-bad)) if method!='full' else 0,
                       goodput_bps=(n-failures)*1280*8/seconds.sum())
        summary.append(row)
s = pd.DataFrame(summary)
s.to_csv(out/'summary.csv',index=False)
for stage,table in s.groupby('stage'):
    table.dropna(axis=1,how='all').to_csv(out/f'{stage}.csv',index=False)
print(s[['stage','depth','alpha','method','units','speedup','miss_pct']].round(3).to_string(index=False))
