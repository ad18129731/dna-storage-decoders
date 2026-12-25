"""Reproduce the 100-read, alpha=1.30 comparison with the standard library."""
import csv
from pathlib import Path
from math import comb
from statistics import mean

def compare():
    groups = {}
    with Path(__file__).with_name("example.csv").open() as stream:
        for row in csv.DictReader(stream):
            assert int(row["r"]) == 100 and float(row["alpha"]) == 1.3
            group = groups.setdefault(row["method"], {})
            key = int(row["index"])
            assert key not in group
            group[key] = int(row["failed"]), float(row["seconds"])
    assert set(groups) == {"Full APP", "D-APP", "AGP", "D-AGP"}
    target = groups["D-AGP"]
    assert len(target) == 100
    for method, group in groups.items():
        assert group.keys() == target.keys()
        failures, times = zip(*group.values())
        print(f"{method:9} {sum(failures):2} failures, {mean(times):.2f} s/block")
    # Exact two-sided McNemar test on discordant pairs.
    delta = [groups["D-APP"][i][0] - target[i][0] for i in target]
    wins, losses = delta.count(1), delta.count(-1)
    n = wins + losses
    p = min(1, 2 * sum(comb(n,k) for k in range(min(wins, losses)+1)) / 2**n)
    print(f"D-AGP vs D-APP: {wins} wins, {losses} losses, p={p:.4f}")

if __name__ == "__main__":
    compare()
