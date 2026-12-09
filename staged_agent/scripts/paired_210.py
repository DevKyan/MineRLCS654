"""
Paired comparison of two runs on the same seeds (for example the 800-1009 runs). Read-only:
it only reads CSVs. Standard library only.

    python scripts/paired_210.py results/final210.csv results/final210_bc.csv
    python scripts/paired_210.py results/final210.csv results/final210_dqfd.csv

Uses the seeds present in both files. For each metric of final210_report.py: counts, the paired
difference B - A with a 95% bootstrap interval over seeds (20,000 resamples, random.Random(0)),
P(B - A <= 0), and the number of seeds where only A or only B succeeded. Deaths are descriptive.
"""

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from final210_report import load  # noqa: E402

METRICS = [("reached find_iron", "find_iron"), ("3 iron ore (episode)", "ore3"),
           ("iron pickaxe", "pickaxe"), ("diamond", "diamond"), ("died (descriptive)", "died")]


def bootstrap(d, resamples=20000, seed=0):
    rng = random.Random(seed)
    n = len(d)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    lo, hi = means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]
    p_le0 = sum(m <= 0 for m in means) / resamples
    return lo, hi, p_le0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a", help="CSV of run A")
    ap.add_argument("b", help="CSV of run B")
    args = ap.parse_args()

    a = {e["seed"]: e for e in load([args.a])}
    b = {e["seed"]: e for e in load([args.b])}
    seeds = sorted(set(a) & set(b))
    if not seeds:
        raise SystemExit("no seeds in common")
    left = len(set(a) ^ set(b))
    print("A = {}\nB = {}\n{} paired seeds, {}-{}; left out: {}\n".format(
        args.a, args.b, len(seeds), seeds[0], seeds[-1], left or "none"))
    print("| metric | A | B | B - A (95% bootstrap) | P(B - A <= 0) | seeds only A / only B |")
    print("|---|---|---|---|---|---|")
    for name, key in METRICS:
        xa = [int(bool(a[s][key])) for s in seeds]
        xb = [int(bool(b[s][key])) for s in seeds]
        d = [y - x for x, y in zip(xa, xb)]
        lo, hi, p = bootstrap(d)
        print("| {} | {} | {} | {:+.3f} ({:+.3f}, {:+.3f}) | {:.3f} | {} / {} |".format(
            name, sum(xa), sum(xb), sum(d) / len(d), lo, hi, p,
            sum(x > y for x, y in zip(xa, xb)), sum(y > x for x, y in zip(xa, xb))))


if __name__ == "__main__":
    main()
