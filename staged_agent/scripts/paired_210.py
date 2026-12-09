"""
Paired comparison of two runs on the same seeds (for example the 800-1009 runs). Read-only:
it only reads CSVs. Standard library only.

    python scripts/paired_210.py results/final210_bc_reconstructed.csv results/final210.csv
    python scripts/paired_210.py results/final210_dqfd.csv results/final210.csv

Uses only the columns seed, furthest_stage and end_reason, so it also reads the reconstructed BC
CSV (which lacks the per-item columns). Uses the seeds present in both files. For each metric:
counts, the paired difference B - A with a 95% bootstrap interval over seeds (20,000 resamples,
random.Random(0)), P(B - A <= 0), and the number of seeds where only A or only B succeeded.
"reached craft_iron" means 3 iron ore were held (the stage is read from the inventory); it equals
final210_report.py's "3 iron ore" for every full CSV in this repository. Deaths are descriptive.
"""

import argparse
import csv
import random

STAGES = ("chop", "craft_wood", "get_stone", "craft_stone", "find_iron", "craft_iron", "find_diamond")
METRICS = [("reached find_iron", "find_iron"), ("reached craft_iron (3 iron ore)", "craft_iron"),
           ("iron pickaxe (reached find_diamond)", "find_diamond"), ("diamond", "diamond"),
           ("died (descriptive)", "died")]


def load(path):
    eps = {}
    for r in csv.DictReader(open(path)):
        seed = int(r["seed"])
        if seed in eps:
            raise SystemExit("seed {} appears twice in {}".format(seed, path))
        reached = STAGES.index(r["furthest_stage"])
        eps[seed] = {
            "find_iron": reached >= STAGES.index("find_iron"),
            "craft_iron": reached >= STAGES.index("craft_iron"),
            "find_diamond": reached >= STAGES.index("find_diamond"),
            "diamond": r["end_reason"] == "diamond",
            "died": r["end_reason"] == "died",
        }
    return eps


def bootstrap(d, resamples=20000, seed=0):
    rng = random.Random(seed)
    n = len(d)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    lo, hi = means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]
    return lo, hi, sum(m <= 0 for m in means) / resamples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a", help="CSV of run A")
    ap.add_argument("b", help="CSV of run B")
    args = ap.parse_args()

    a, b = load(args.a), load(args.b)
    seeds = sorted(set(a) & set(b))
    if not seeds:
        raise SystemExit("no seeds in common")
    left = len(set(a) ^ set(b))
    print("A = {}\nB = {}\n{} paired seeds, {}-{}; left out: {}\n".format(
        args.a, args.b, len(seeds), seeds[0], seeds[-1], left or "none"))
    print("| metric | A | B | B - A (95% bootstrap) | P(B - A <= 0) | seeds only A / only B |")
    print("|---|---|---|---|---|---|")
    for name, key in METRICS:
        xa = [int(a[s][key]) for s in seeds]
        xb = [int(b[s][key]) for s in seeds]
        d = [y - x for x, y in zip(xa, xb)]
        lo, hi, p = bootstrap(d)
        print("| {} | {} | {} | {:+.3f} ({:+.3f}, {:+.3f}) | {:.3f} | {} / {} |".format(
            name, sum(xa), sum(xb), sum(d) / len(d), lo, hi, p,
            sum(x > y for x, y in zip(xa, xb)), sum(y > x for x, y in zip(xa, xb))))


if __name__ == "__main__":
    main()
