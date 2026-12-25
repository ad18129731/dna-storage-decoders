"""Compare round-by-round decoder traces on retries and parity-valid errors."""
import csv
from hashlib import sha256
from unittest.mock import patch

from . import ROOT, METHODS
from .run import fast, family, sample
import posterior_run as independent


def trace(key, mode, reverse):
    """Check both branches against fresh standalone calls using the same reads."""
    _, a, i = key
    inputs = sample(key)
    code, cfg, x, words = inputs
    independent.code = code
    independent.models = {a: cfg}
    decode = fast.decode
    log = []

    def record(code, gamma, limit):
        y, ok, it, ext = decode(code, gamma, limit)
        stamp = sha256()
        for array in (gamma, y, ext):
            stamp.update(array.tobytes())
        log.append((stamp.digest(), int(ok), it))
        return y, ok, it, ext

    order = (True, False) if reverse else (False, True)
    rows = []
    with patch.object(fast, 'decode', record):
        paths = family(inputs, mode, order)
        first = log[0]
        offset = 1
        for name, path in paths.items():
            m = METHODS.index(name)
            stop = offset + len(path) - 1
            shared = [first] + log[offset:stop]
            offset = stop
            start = len(log)
            result = independent.decode(m, a, x, words)
            if shared != log[start:]:
                raise AssertionError((key, name, 'Different likelihoods, decisions or messages'))
            rows.append([a, i, name, len(shared), result[4], result[5], 'match'])
    return rows


def main():
    cases = [(110, 59), (120, 29), (120, 79)]
    rows = []
    with (ROOT.parent/'posterior/blocks.csv').open() as handle:
        saved = {(int(r['a100']), int(r['index']), r['method']): r for r in csv.DictReader(handle)}
    for j, (a, i) in enumerate(cases):
        for mode in ('full', 'agp'):
            for row in trace(('waterfall', a, i), mode, j % 2 == 1):
                r = saved[tuple(row[:3])]
                if row[3:6] != [int(r[k]) for k in ('rounds', 'errors', 'syndrome_zero')]:
                    raise AssertionError((row, 'Historical endpoint mismatch'))
                rows.append(row)
        print(a, i, 'matched', flush=True)
    with (ROOT/'path_checks.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow(['a100', 'index', 'method', 'rounds', 'errors', 'syndrome_zero', 'trace'])
        w.writerows(rows)


if __name__ == '__main__':
    main()
