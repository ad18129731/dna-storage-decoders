"""Check paired inputs, construct complete summaries, and compare decoder costs."""
import csv
import json
import math
from collections import Counter
from itertools import combinations
from statistics import median

from .run import ROOT, PREVIOUS, NEW, SCALES, COLUMNS, check, path, protocol, base
from posterior_suite.analyze import interval
import numpy as np

METHODS = tuple(base.methods)
BOOT = 5000


def write_table(name, records):
    dest = ROOT / name
    temporary = dest.with_suffix('.tmp')
    with temporary.open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(dest)


def original_data():
    rows = {}
    with (ROOT.parent/'posterior'/'blocks.csv').open(newline='') as f:
        reader = csv.reader(f)
        assert next(reader) == COLUMNS
        for r in reader:
            convert = [int, int, int, str, float, int, int, int, int, int, int]
            assert len(r) == len(convert)
            row = [fn(value) for fn, value in zip(convert, r)]
            rows.setdefault(tuple(row[:2]), []).append(row)
    assert set(rows) == {(a,i) for a in PREVIOUS for i in range(100)}
    for (a,i), block in rows.items():
        check((a,i), dict(rows=block, a100=a, index=i, threshold=0.))
    return rows


def read_data():
    if not __debug__ or protocol() != json.loads((ROOT/'protocol.json').read_text()):
        raise RuntimeError('Enable validation and use the recorded runtime and inputs.')
    rows = original_data()
    assert set((ROOT/'raw').glob('*.json')) == {path((a,i)) for a in NEW for i in range(100)}
    thresholds = {}
    for a in NEW:
        for i in range(100):
            key = (a, i)
            data = json.loads(path(key).read_text())
            check(key, data)
            assert thresholds.setdefault(a, data['threshold']) == data['threshold']
            assert key not in rows
            rows[key] = data['rows']
    assert len(rows) == 700
    # One method in each of four positions, 25 times per position per scale.
    blocks = []
    for (a,i), group in sorted(rows.items()):
        for row in group:
            record = dict(zip(COLUMNS,row))
            record.update(alpha=a/100, feedback='posterior', matrix_seed=0, stream=481203,
                          phase='extension' if a in NEW else 'previous', failed=int(row[7]>0),
                          undetected=int(row[7]>0 and row[8]==1))
            blocks.append(record)
    keys = Counter((r['a100'],r['method'],r['order']) for r in blocks)
    assert len(blocks)==2800 and len(keys)==7*4*4 and set(keys.values())=={25}
    return blocks


def mcnemar(rescued,lost):
    n = rescued + lost
    return min(1.,2*sum(math.comb(n,i) for i in range(min(rescued,lost)+1))/2**n)


def comparisons(blocks, scales, name, rng):
    n = 100*len(scales)
    # Resample the same trial indices for every method within each scale.
    draws = rng.integers(0,100,size=(BOOT,len(scales),100),dtype=np.int32)
    draws += (100*np.arange(len(scales),dtype=np.int32))[None,:,None]
    summary, paired = [], []
    failures, totals, sampled = {}, {}, {}
    ordered = [(a,i) for a in scales for i in range(100)]
    for m in METHODS:
        sub = [r for r in blocks if r['a100'] in scales and r['method']==m]
        assert [(r['a100'],r['index']) for r in sub] == ordered
        failures[m] = np.array([r['failed'] for r in sub],dtype=bool)
        k = int(failures[m].sum())
        times = np.array([r['seconds'] for r in sub])
        totals[m] = math.fsum(times)
        sampled[m] = times[draws].sum(axis=(1,2))
        lo,hi = interval(n,k) if len(scales)==1 else ('','')
        low_s,high_s = np.quantile(sampled[m]/n,[.025,.975])
        summary.append(dict(group=name,method=m,blocks=n,failures=k,bler=k/n,
                            bler_low95=lo,bler_high95=hi,total_s=totals[m],mean_s=totals[m]/n,
                            mean_s_low95=low_s,mean_s_high95=high_s,median_s=median(times),
                            p95_s=float(np.quantile(times,.95)),speedup_vs_full=totals['Full APP']/totals[m],
                            mean_rounds=sum(r['rounds'] for r in sub)/n,
                            mean_iterations=sum(r['iterations'] for r in sub)/n,
                            at_limit=sum(r['rounds']==20 for r in sub),
                            undetected=sum(r['undetected'] for r in sub)))
    for u,v in combinations(METHODS,2):
        saved = int((failures[u] & ~failures[v]).sum())
        lost = int((~failures[u] & failures[v]).sum())
        speed = totals[u]/totals[v]
        lo,hi = np.quantile(sampled[u]/sampled[v],[.025,.975])
        assert saved-lost == failures[u].sum()-failures[v].sum()
        paired.append(dict(group=name,baseline=u,alternative=v,blocks=n,
                           rescued=saved,lost=lost,delta_bler=(lost-saved)/n,
                           mcnemar_p=mcnemar(saved,lost),speedup=speed,speedup_low95=lo,
                           speedup_high95=hi,time_saved_fraction=1-1/speed))
    return summary,paired


def main():
    blocks = read_data()
    rng = np.random.default_rng(152370)
    summary, paired = [], []
    groups = [(f'{a/100:.2f}',(a,)) for a in SCALES] + [('previous',PREVIOUS),('extension',NEW),('all',SCALES)]
    for name,scales in groups:
        rows,tests = comparisons(blocks,scales,name,rng)
        summary.extend(rows)
        paired.extend(tests)
        print(name, '  '.join(f"{r['method']} {r['failures']}/{r['blocks']}, {r['total_s']:.2f}s" for r in rows))
    with (ROOT.parent/'posterior'/'summary.csv').open() as f:
        for row in csv.DictReader(f):
            group = 'previous' if row['alpha']=='all' else f"{float(row['alpha']):.2f}"
            [new] = [r for r in summary if r['group']==group and r['method']==row['method']]
            assert int(row['errors'])==new['failures'] and math.isclose(float(row['total_s']),new['total_s'])
    sessions = [json.loads(f.read_text()) for f in ROOT.glob('timing-*.json')]
    assert sum(t['blocks'] for t in sessions)==300
    print('Wall seconds for the new run',sum(t['wall_s'] for t in sessions))
    print('Combined decoder seconds for the new run', sum(r['total_s'] for r in summary if r['group']=='extension'))
    write_table('blocks.csv',blocks)
    write_table('summary.csv',summary)
    write_table('paired.csv',paired)


if __name__ == '__main__':
    main()
