"""Summarize the factorial experiment, keeping feedback protocols paired."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from math import comb
import numpy as np

ROOT=Path(__file__).resolve().parent
ARMS=('D-APP','Output only','Alignment only','D-AGP')
KINDS=('posterior','extrinsic')

def write(name,rows):
    with (ROOT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def load():
    blocks=[json.loads(p.read_text()) for p in sorted((ROOT/'raw').glob('*.json'))]
    assert len({(b['alpha'],b['index']) for b in blocks})==len(blocks)
    for b in blocks:
        assert set(b['paths'])==set(ARMS)
        for arm in ARMS:
            paths=b['paths'][arm]
            assert set(paths)==set(KINDS)
            assert paths['posterior'][0]==paths['extrinsic'][0]
            for path in paths.values():
                assert 1<=len(path)<=20
                for i,r in enumerate(path):
                    assert (r['parity'] and i==len(path)-1) or (not r['parity'] and r['iterations']==20)
                    if i:
                        assert path[i-1]['errors']-r['corrected']+r['new_errors']==r['errors']
                assert path[-1]['parity'] or len(path)==20
        assert b['paths']['Output only']['posterior'][0]['omitted']==b['paths']['Alignment only']['posterior'][0]['omitted']==b['paths']['D-AGP']['posterior'][0]['omitted']
    return blocks


def summarize(blocks):
    rows=[]; paired=[]; rounds=[]; contrasts=[]
    groups=[(str(a),[b for b in blocks if b['alpha']==a]) for a in sorted({b['alpha'] for b in blocks})]+[('all',blocks)]
    rng=np.random.default_rng(81842)
    for scale,group in groups:
        n=len(group)
        # Paired stratified bootstrap (all group stratifies by alpha).
        indices=np.concatenate([rng.choice(ids,size=(10000,len(ids)),replace=True) for a in sorted({b['alpha'] for b in group}) for ids in [np.flatnonzero([b['alpha']==a for b in group])]],axis=1)
        for kind in KINDS:
            baseline=[b['paths']['D-APP'][kind] for b in group]
            f0=np.array([h[-1]['errors']>0 for h in baseline]);t0=np.array([sum(r['seconds'] for r in h) for h in baseline])
            for arm in ARMS:
                paths=[b['paths'][arm][kind] for b in group]
                first=[h[0] for h in paths]
                fails=np.array([h[-1]['errors']>0 for h in paths]);times=np.array([sum(r['seconds'] for r in h) for h in paths]);
                rows.append(dict(alpha100=scale,feedback=kind,method=arm,n=n,failures=int(fails.sum()),undetected=sum(h[-1]['errors']>0 and h[-1]['parity'] for h in paths),total_seconds=times.sum(),
                    mean_rounds=mean(len(h) for h in paths),mean_iterations=mean(sum(r['iterations'] for r in h) for h in paths),
                    app_seconds=sum(sum(r['app'] for r in h) for h in paths),ldpc_seconds=sum(sum(r['ldpc'] for r in h) for h in paths),prep_seconds=sum(sum(r['prep'] for r in h) for h in paths),
                    first_solved=sum(r['errors']==0 for r in first),first_inner_errors=mean(r['inner_errors'] for r in first),first_ldpc_errors=mean(r['errors'] for r in first),first_candidates=mean(r['candidates'] for r in first),first_omitted=mean(r['omitted'] for r in first),
                    first_nll=mean(r['nll'] for r in first),first_post_nll=mean(r['post_nll'] for r in first),first_entropy=mean(r['entropy'] for r in first),first_wrong_conf=sum(r['wrong_conf_sum'] for r in first)/max(1,sum(r['inner_errors'] for r in first)),first_wrong_confident=mean(r['wrong_confident'] for r in first)))
                if arm!='D-APP':
                    rescued=int((f0 & ~fails).sum());lost=int((~f0 & fails).sum());discordant=rescued+lost
                    p=min(1.,2*sum(comb(discordant,i) for i in range(min(rescued,lost)+1))/2**discordant)
                    boot=t0[indices].sum(1)/times[indices].sum(1)
                    paired.append(dict(alpha100=scale,feedback=kind,method=arm,n=n,rescued=rescued,lost=lost,p=p,speedup=t0.sum()/times.sum(),lo95=np.quantile(boot,.025),hi95=np.quantile(boot,.975)))
        # First pass is identical under both feedback protocols. Resample blocks, not symbols.
        comparisons=[('Alignment only','D-APP'),('Output only','D-APP'),('D-AGP','D-APP'),('D-AGP','Alignment only'),('D-AGP','Output only')]
        for test,ref in comparisons:
            for field in ('inner_errors','errors','nll','post_nll'):
                diff=np.array([b['paths'][test]['posterior'][0][field]-b['paths'][ref]['posterior'][0][field] for b in group])
                lo,hi=np.quantile(diff[indices].mean(1),[.025,.975])
                contrasts.append(dict(alpha100=scale,method=test,reference=ref,n=n,metric=field,difference=diff.mean(),lo95=lo,hi95=hi))
        # Round-by-round all-block curves hold final outcome fixed after stopping.
        for kind in KINDS:
            for arm in ARMS:
                paths=[b['paths'][arm][kind] for b in group]
                for rd in range(1,21):
                    cur=[h[min(rd,len(h))-1] for h in paths]
                    active=[h[rd-1] for h in paths if len(h)>=rd]
                    rounds.append(dict(alpha100=scale,feedback=kind,method=arm,n=n,round=rd,active=len(active),mean_errors=mean(r['errors'] for r in cur),
                    solved=sum(r['errors']==0 and r['parity'] for r in cur),active_mean_candidates=mean(r['candidates'] for r in active) if active else '',active_mean_omitted=mean(r['omitted'] for r in active) if active else '',active_errors=mean(r['errors'] for r in active) if active else ''))
    write('summary.csv',rows);write('paired.csv',paired);write('convergence.csv',rounds);write('first_pass_contrasts.csv',contrasts)
    raw=[]
    for b in blocks:
        for arm in ARMS:
            for kind in KINDS:
                for i,r in enumerate(b['paths'][arm][kind],1):
                    raw.append(dict(alpha100=b['alpha'],index=b['index'],method=arm,feedback=kind,round=i,**r))
    # First rounds lack correction/drop diagnostics, so use a complete field list.
    cols=list(dict.fromkeys(k for row in raw for k in row))
    with (ROOT/'rounds.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(raw)
    return rows

if __name__=='__main__':
    blocks=load()
    rows=summarize(blocks)
    print('Validated and summarized',len(blocks),'matched blocks.')
    for r in rows:
        if r['alpha100']=='all':print(r['feedback'],r['method'],r['failures'],round(r['mean_rounds'],2),round(r['first_ldpc_errors'],1),round(r['first_nll'],3),round(r['total_seconds'],1))
