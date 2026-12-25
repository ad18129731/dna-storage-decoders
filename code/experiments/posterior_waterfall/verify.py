"""Independently verify totals, paired counts and any new parity-valid errors."""
import csv
import json
import math

from .run import RAW, ROOT, NEW, base
from posterior_suite.run import sample, update
import numpy as np


def syndrome(code, x):
    # Direct GF(256) polynomial products, independent of the decoder tables.
    checks = np.zeros(768, dtype=int)
    for j, c, h in zip(code['edge_var'], code['edge_chk'], code['coef']):
        value = int(x[j])
        h = int(h)
        while h:
            if h & 1:
                checks[c] ^= value
            value <<= 1
            if value > 255:
                value ^= 0x11D
            h >>= 1
    return checks


def verify_case(row):
    a, i, _, m = row[:4]
    code, cfg, sent, words = sample(('waterfall',a,i))
    prior = None
    iterations = 0
    for rd in range(1,21):
        mode = 'agp' if m in ('AGP','D-AGP') else 'full'
        g, *_ = base.fast.inner(words,cfg,mode,prior)
        y, ok, it, ext = base.fast.decode(code,g)
        iterations += it
        if ok:
            break
        prior = update(g,ext,prior,m.startswith('D-'))
    mismatch = int(np.sum(y != sent))
    assert ok and [rd,iterations,mismatch] == row[5:8]
    for word in (sent,y,y^sent):
        assert not syndrome(code,word).any()
    info = int(np.sum(y[code['nonpiv']] != sent[code['nonpiv']]))
    assert info>0
    print(f'{a/100:.2f} block {i} {m} round {rd}, {mismatch} symbol errors including {info} payload errors, independent syndrome zero',flush=True)


def main():
    if not __debug__:
        raise RuntimeError('Enable validation')
    rows = [r for p in RAW.glob('*.json') for r in json.loads(p.read_text())['rows']]
    assert len(rows)==len({(r[0],r[1],r[3]) for r in rows})==1200
    with (ROOT/'summary.csv').open() as f:
        summary = list(csv.DictReader(f))
    with (ROOT/'paired.csv').open() as f:
        tests = list(csv.DictReader(f))
    for a in [*NEW,None]:
        group = f'{a/100:.2f}' if a else 'extension'
        failures, totals = {}, {}
        for m in base.methods:
            sample_rows = [r for r in rows if (a is None or r[0]==a) and r[3]==m]
            failures[m] = {(r[0],r[1]) for r in sample_rows if r[7]>0}
            totals[m] = sum(r[4] for r in sample_rows)
            [s] = [r for r in summary if r['group']==group and r['method']==m]
            assert len(sample_rows)==int(s['blocks']) and len(failures[m])==int(s['failures'])
            assert math.isclose(totals[m],float(s['total_s']))
        paired = [x for x in tests if x['group']==group]
        assert len(paired)==6
        for test in paired:
            u,v=test['baseline'],test['alternative']
            assert len(failures[u]-failures[v])==int(test['rescued'])
            assert len(failures[v]-failures[u])==int(test['lost'])
            assert math.isclose(totals[u]/totals[v],float(test['speedup']))
    print('Verified totals and pair counts directly from 300 raw checkpoints.',flush=True)
    for row in sorted(rows):
        if row[7] and row[8]:
            verify_case(row)


if __name__=='__main__':
    main()
