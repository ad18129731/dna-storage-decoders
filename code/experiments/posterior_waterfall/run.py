"""Resume the 300 additional matched blocks using the original independent decoder timer."""
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
from multiprocessing import get_context

for key in ('VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'

import posterior_run as base
from posterior_suite.run import save, signature

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'raw'
PREVIOUS = (105, 110, 115, 120)
NEW = (125, 130, 135)
SCALES = PREVIOUS + NEW
COLUMNS = 'a100 index order method seconds rounds iterations errors syndrome_zero first_errors first_iterations'.split()
WORKERS = 5


def init_worker():
    # Leave base.job, its sample generator, its timers and its calibration untouched.
    base.alphas = list(SCALES)
    base.init()


def trial(key):
    rows = base.job(key)
    return dict(a100=key[0], index=key[1], threshold=float(base.models[key[0]][2]['agp']), rows=rows)


def protocol():
    sig = signature()
    for name in ('posterior_run.py', 'posterior_waterfall/run.py', 'kernels.cpp', 'posterior/blocks.csv'):
        sig['inputs'][name] = hashlib.sha256((ROOT.parent / name).read_bytes()).hexdigest()
    sig.update(scales=list(NEW), per_scale=100, workers=WORKERS, matrix_seed=0,
               stream=481203, timing='separate', r=100, N=2048, M=768, rounds=20, iterations=20)
    return sig


def check(key, data):
    a, i = key
    assert (data['a100'], data['index']) == key and math.isfinite(data['threshold'])
    rows = data['rows']
    assert len(rows) == 4
    first = {}
    for j, (k, row) in enumerate(zip((0,1,3,2), rows), 1):
        method = base.methods[(i + SCALES.index(a) + k) % 4]
        assert row[:4] == [a, i, j, method]
        seconds, rd, it, errors, parity, fe, fi = row[4:]
        assert math.isfinite(seconds) and seconds > 0 and 1 <= rd <= 20
        assert 20*(rd-1) < it <= 20*rd and 1 <= fi <= 20
        assert 0 <= fe <= 2048 and 0 <= errors <= 2048 and parity in (0, 1)
        assert parity or (errors > 0 and rd == 20 and it == 400)
        if rd == 1:
            assert (fe, fi) == (errors, it)
        else:
            assert fe > 0 and fi == 20
        first[method] = (fe, fi)
    assert first['Full APP'] == first['D-APP'] and first['AGP'] == first['D-AGP']


def path(key):
    return RAW / ('%d-%03d.json' % key)


def main():
    if not __debug__ or Path.cwd() != ROOT.parent:
        raise RuntimeError('Run from project root with checks enabled')
    RAW.mkdir(exist_ok=True)
    manifest = ROOT / 'protocol.json'
    sig = protocol()
    if manifest.exists():
        if json.loads(manifest.read_text()) != sig:
            raise RuntimeError('Changed inputs, keep these checkpoints separate')
    elif any(RAW.glob('*.json')):
        raise RuntimeError('Existing checkpoints without protocol')
    else:
        save(manifest, sig)
    pending = []
    for i in range(100):
        for a in reversed(NEW):
            key = a, i
            if path(key).exists():
                check(key, json.loads(path(key).read_text()))
            else:
                pending.append(key)
    if not pending:
        print('Verified all 300 matched blocks.')
        return
    print('Starting',len(pending),'blocks on',WORKERS,'workers',flush=True)
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=get_context('spawn'), initializer=init_worker) as pool:
        jobs = {pool.submit(trial, key): key for key in pending}
        for j, future in enumerate(as_completed(jobs), 1):
            result = future.result()
            key = jobs[future]
            check(key, result)
            save(path(key), result)
            if j <= 3 or j % 10 == 0 or j == len(jobs):
                print(f'{300-len(pending)+j}/300 matched blocks, {perf_counter()-start:.1f} s',flush=True)
    timing = dict(workers=WORKERS, blocks=len(pending), wall_s=perf_counter()-start)
    save(ROOT / f'timing-{300-len(pending):03d}.json', timing)
    print(timing, flush=True)


if __name__ == '__main__':
    main()
