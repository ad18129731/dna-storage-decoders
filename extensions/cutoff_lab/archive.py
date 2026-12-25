"""Recheck two archived matched experiments and summarize common policies.

Run with python3 cutoff_lab/archive.py from the project root. Within each
read depth, resample matched block IDs within each alpha, preserving each
scale's original number of blocks. Intervals describe block variation only.
The 50-read data were used to develop policies, so these are descriptive
comparisons. The two archives have different timing sessions and designs.
"""
import csv
import hashlib
import math
import random
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
METHODS = ("Original", "TwoStage", "Wide", "Full")
DRAWS = 5000
SEED = 709812
FILES = {
    "pruning50/blocks.csv": (
        "59f0f3b7b0e742b54a988b0c9ab69723ca44f54b513b7ed99e934144255d3cf2",
        "method", ("Q97", "Retry99.9", "Q99.9", "D-APP"),
    ),
    "cutoff_depth/blocks.csv": (
        "4b86b231b42d0e3289207a0fafb12b9bd5939f3b4a5a54754f2392f96210f4f7",
        "policy", ("97/97", "97/99.9", "99.9/99.9", "D-APP"),
    ),
}


def load():
    groups = defaultdict(dict)
    for relative, (digest, field, labels) in FILES.items():
        file = ROOT / relative
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source changed: {relative}")
        mapping = dict(zip(labels, METHODS))
        with file.open(newline="") as f:
            for row in csv.DictReader(f):
                r = int(row["r"])
                # pruning50 also contains partial high-depth experiments.
                if (field == "method" and r != 50) or row[field] not in mapping:
                    continue
                a = round(100 * float(row["alpha"]))
                i = int(row["index"])
                key = (r, a, i)
                name = mapping[row[field]]
                assert name not in groups[key]
                failed, undetected = map(int, (row["failed"], row["undetected"]))
                wrong = int(row["errors" if r == 50 else "wrong_symbols"])
                rounds, sec = int(row["rounds"]), float(row["seconds"])
                assert failed == int(wrong > 0) and 0 <= undetected <= failed
                assert 1 <= rounds <= 20 and 0 < sec < math.inf
                groups[key][name] = (failed, undetected, rounds, sec)
    expected = set()
    for r, start, end in [(50, 60, 95), (60, 65, 100), (70, 70, 105),
                          (80, 75, 110), (90, 85, 115), (100, 90, 120)]:
        for a in range(start, end + 1, 5):
            indices = range(100) if r == 50 else range(100, 200 if a == end else 120)
            expected.update((r, a, i) for i in indices)
    assert set(groups) == expected and len(groups) == 1960
    strata = defaultdict(lambda: defaultdict(list))
    for (r, a, i), data in sorted(groups.items()):
        assert set(data) == set(METHODS)
        strata[r][a].append(data)
    return strata


def quantile(sorted_values, p):
    h = p * (len(sorted_values) - 1)
    k = int(h)
    return sorted_values[k] + (h - k) * (sorted_values[k + 1] - sorted_values[k])


def bootstrap(r, by_scale):
    rng = random.Random(SEED + r)
    pairs = [[tuple(row[m][3] for m in METHODS) for row in block]
             for block in by_scale.values()]
    distributions = {name: [] for name in METHODS}
    for _ in range(DRAWS):
        totals = [0.0] * len(METHODS)
        for population in pairs:
            for j, column in enumerate(zip(*rng.choices(population, k=len(population)))):
                totals[j] += sum(column)
        for name, total in zip(METHODS, totals):
            distributions[name].append(total / totals[1])
    for series in distributions.values():
        series.sort()
    return {name: (quantile(s, 0.025), quantile(s, 0.975))
            for name, s in distributions.items()}


def summarize(r, rows, a=None, intervals=None):
    file = "pruning50/blocks.csv" if r == 50 else "cutoff_depth/blocks.csv"
    base = math.fsum(row["TwoStage"][3] for row in rows)
    for name in METHODS:
        fails, hidden, rounds, seconds = zip(*(row[name] for row in rows))
        n, sec = len(rows), math.fsum(seconds)
        rec = dict(r=r)
        if a is not None:
            rec["alpha"] = f"{a / 100:.2f}"
        rec.update(method=name, blocks=n, failures=sum(fails), bler=sum(fails) / n,
                   undetected=sum(hidden), seconds=sec, mean_rounds=sum(rounds) / n,
                   time_ratio=sec / base)
        if intervals:
            rec.update(ratio_low95=intervals[name][0], ratio_high95=intervals[name][1],
                       bootstrap_draws=DRAWS, bootstrap_seed=SEED + r)
        rec.update(source=file, source_sha256=FILES[file][0])
        yield rec


def main():
    per_scale, per_depth = [], []
    for r, strata in load().items():
        for a, rows in strata.items():
            per_scale.extend(summarize(r, rows, a=a))
        all_rows = [row for rows in strata.values() for row in rows]
        per_depth.extend(summarize(r, all_rows, intervals=bootstrap(r, strata)))
    assert len(per_scale) == 184 and len(per_depth) == 24
    for method, failures, hidden, secs in zip(
        METHODS, (71, 0, 4, 12), (1, 0, 0, 0),
        (2346.08912846609, 1774.380193982739, 1791.610339334235, 2400.367236596532),
    ):
        for table in (per_scale, per_depth):
            group = [u for u in table if u["method"] == method]
            assert sum(u["blocks"] for u in group) == 1960
            assert sum(u["failures"] for u in group) == failures
            assert sum(u["undetected"] for u in group) == hidden
            assert math.isclose(math.fsum(u["seconds"] for u in group), secs, rel_tol=1e-11)
        print(method, 1960, failures, hidden, secs)
    for file, table in [("history.csv", per_scale), ("history_by_depth.csv", per_depth)]:
        with (OUT / file).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)


if __name__ == "__main__":
    main()
