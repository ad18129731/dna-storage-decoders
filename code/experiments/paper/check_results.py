"""Rebuild the original study tables from final printed output and cross-check local data.
No simulation, network access, or native decoder libraries are needed.
"""
import ast
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
NAMES = {"Full": "Full APP", "Damped": "D-APP", "AGP": "D-AGP"}


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def exact_p(gained, lost):
    n = gained + lost
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(gained, lost) + 1)) / 2**n)


def bounds(n, k):
    """Invert the binomial CDF for two-sided pointwise 95% Clopper-Pearson limits."""
    def invert(m, target):
        left, right = 0., 1.
        coeff = [math.comb(n, i) for i in range(m + 1)]
        for _ in range(60):
            p = (left + right) / 2
            cdf = math.fsum(c * p**i * (1 - p)**(n-i) for i, c in enumerate(coeff))
            if cdf > target:
                left = p
            else:
                right = p
        return (left + right) / 2
    return invert(k - 1, .975) if k else 0., invert(k, .025) if k < n else 1.


def original():
    head = (EVIDENCE / "last_report_head.txt").read_text().splitlines()
    tail = (EVIDENCE / "last_report_tail.txt").read_text().splitlines()
    progress = (EVIDENCE / "progress.txt").read_text().splitlines()
    assert progress[0] == "Completed 1400" and "Undetected 1" in tail
    bad = head[0].split(",")
    assert bad[:3] == ["1.35", "152", "AGP"] and bad[4:6] == ["1", "1"]
    summary = {}
    for line in head[3:]:
        a, m, n, k, bler, seconds, retries, k4, rounds, goodput = line.split()
        n, k = int(n), int(k)
        assert n == 200 and k / n == float(bler) and (a, m) not in summary
        lo, hi = bounds(n, k)
        summary[a, m] = dict(alpha=a, feedback="extrinsic", method=NAMES[m], source_label=m,
            blocks=n, failures=k, bler=k/n, lo95=lo, hi95=hi, mean_s=float(seconds),
            retries=int(retries), failures_at_4=int(k4), mean_rounds=float(rounds),
            goodput_bps=float(goodput), undetected=int(a == bad[0] and m == bad[2]))
    assert len(summary) == 21
    for line in progress[1:]:
        a, count, records = line.split(maxsplit=2)
        for m, errors, mean_s in ast.literal_eval(records):
            r = summary[a, m]
            assert (r["blocks"], r["failures"]) == (int(count), errors)
            assert abs(r["mean_s"] - mean_s) < .0051

    # Pooled table column order follows the study's analyze.py. Only these three
    # rows are printed at full precision. Pointwise printed times have 4 decimals.
    details = []
    for cols in csv.reader(tail[-3:]):
        a, m = cols[:2]
        assert a == 'pooled' and len(cols) == 25
        subset = [r for (scale, method), r in summary.items() if method == m and scale != a]
        r = dict(alpha=a, feedback="extrinsic", method=NAMES[m], source_label=m,
            blocks=int(cols[2]), failures=int(cols[3]), bler=float(cols[4]), lo95="", hi95="",
            mean_s=float(cols[7]), retries=int(cols[12]), failures_at_4=int(cols[15]),
            mean_rounds=float(cols[18]), goodput_bps=float(cols[17]), undetected=int(cols[14]))
        for field in ("blocks", "failures", "retries", "failures_at_4", "undetected"):
            assert sum(v[field] for v in subset) == r[field]
        for field in ("mean_s", "mean_rounds"):
            assert abs(sum(v[field] for v in subset)/7 - r[field]) < .000051
        assert r["blocks"] == 1400 and r["bler"] == r["failures"]/r["blocks"]
        assert math.isclose(sum(map(float, cols[20:23])), r["mean_s"])
        summary[a, m] = r
        details.append(dict(method=NAMES[m], mean_s=r["mean_s"], mean_s_lo95=cols[8],
            mean_s_hi95=cols[9], median_s=cols[10], p95_s=cols[11], mean_iterations=cols[19],
            prep_s=cols[20], app_s=cols[21], ldpc_s=cols[22],
            first_s=cols[23], first_candidates=cols[24]))
    pairs = []
    for line in tail[3:tail.index("Undetected 1")]:
        a, b, m, count, ratio, lo, hi, saved, g, l, delta, p, half = line.split()
        baseline, test = summary[a, b], summary[a, m]
        n, g, l = int(count), int(g), int(l)
        assert baseline["blocks"] == test["blocks"] == n
        assert baseline["failures"] - test["failures"] == g - l
        assert abs((l-g)/n - float(delta)) < .000051
        assert abs(baseline["mean_s"]/test["mean_s"] - float(ratio)) < .0006
        assert abs(exact_p(g, l) - float(p)) < .000051
        pairs.append(dict(alpha=a, feedback="extrinsic", baseline=NAMES[b], method=NAMES[m],
            blocks=n, speedup=ratio, speedup_lo95=lo, speedup_hi95=hi, saved_pct=saved,
            rescued=g, lost=l, bler_difference=(l-g)/n, exact_p=exact_p(g,l), at_most_half_time=int(half)))
    assert len(pairs) == 16
    for row in pairs[-2:]:
        for key in ("rescued", "lost", "at_most_half_time"):
            assert row[key] == sum(v[key] for v in pairs[:-2] if v["baseline"] == row["baseline"])
    print("Original matched trials verified from printed totals and pair counts")
    print("Stopped before feedback:", sum(1400 - summary["pooled", m]["retries"] for m in NAMES))
    return list(summary.values()), pairs, details


def local():
    # Match by alpha and index only within the independently timed local cohort.
    data = read_csv(ROOT.parent / "posterior_suite/blocks.csv")
    assert len(data) == 3792 and {r["feedback"] for r in data} == {"posterior"}
    rows = [r for r in data if r["design"] == "waterfall"]
    index = {(r["alpha"], r["index"], r["method"]):r for r in rows}
    assert len(index) == len(rows) == 1600
    result = []
    for row in read_csv(ROOT.parent / "posterior/paired.csv"):
        if row["alternative"] != "D-AGP":
            continue
        m = row["baseline"]
        pairs = [(r, index[a, i, "D-AGP"]) for (a,i,name),r in index.items() if name == m]
        errors = [(int(u["errors"])>0, int(v["errors"])>0) for u,v in pairs]
        gained, lost = errors.count((True, False)), errors.count((False, True))
        p = exact_p(gained, lost)
        ratio = sum(float(u["seconds"]) for u,v in pairs)/sum(float(v["seconds"]) for u,v in pairs)
        assert len(pairs)==400 and (gained,lost)==(int(row["rescued"]), int(row["lost"]))
        assert math.isclose(p, float(row["mcnemar_p"])) and math.isclose(ratio, float(row["speedup"]))
        result.append(dict(baseline=m, method="D-AGP", feedback="posterior", blocks=len(pairs),
            baseline_failures=sum(t[0] for t in errors), failures=sum(t[1] for t in errors),
            rescued=gained, lost=lost, exact_p=p, speedup=ratio, speedup_lo95=row["speedup_low95"],
            speedup_hi95=row["speedup_high95"]))
    assert len(result) == 3
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    summary, paired, stages = original()
    posterior = local()
    save("original_summary.csv", summary)
    save("original_paired.csv", paired)
    save("original_stages.csv", stages)
    save("posterior_paired.csv", posterior)
    print("Local posterior paired counts, ratios and tests agree with the 400-block analysis.")
