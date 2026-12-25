"""Replay a fallback through the original study code and verify results."""
import study as s
import numpy as np
import json
from pathlib import Path
code = s.make_ldpc(2048,768,dv=2,seed=1,cache_dir='cache')
for path in sorted(Path('raw').glob('*.json')):
    record = json.loads(path.read_text())
    methods = [m for m in ['agp','gd64'] if len(record['runs'][m])==2]
    if not methods:
        continue
    m = methods[0]
    rng = np.random.default_rng(record['seed'])
    model = s.setup(record['alpha'],100)
    x = s.ldpc_encode(code,rng.integers(256,size=code['K']))
    words = [s.transmit(row,100,model[0],rng) for row in x.reshape(-1,s.N)]
    actual = s.decode(words,x,model,m,code)['history']
    project = lambda h: [(r['errors'],r['iterations'],r['parity']) for r in h]
    assert project(actual)==project(record['runs'][m])
    print('Verified',path,m,project(actual))
    break
else:
    raise RuntimeError('No two-round example')
