"""
2x2 report: find_iron weights (PPO 200k, BC iron_all) x team controller (K2 = v2, K3 = v3), seeds
600-699, paired by seed (COMPARE_PLAN.md, "2x2 pre-registration", 2026-12-04). Read-only: it only
reads result CSVs.

    python scripts/compare_2x2.py \
        --ppo-v2 compare/arm_v2/results/cmp600_v2_a.csv,... \
        --ppo-v3 results/cmp600_v3_a.csv,... \
        --bc-v2  compare/arm_v2/results/cmpbc600_v2_a.csv,... \
        --bc-v3  compare/arm_v3k/results/cmpbc600_v3_a.csv,...

Seed-prefix rule: the seeds used are the longest run 600, 601, ... in which every seed has an
episode in all four cells. Counting stops at the first seed missing from any cell, and any seed
after that is left out. Missing CSV files are allowed (a chunk that never ran), and the files
present are listed.

Per seed and cell:
    reached   reached find_iron (find_iron in stage_entered_at)
    ore1      >= 1 iron ore gained during find_iron (stage_gained["find_iron"]["iron_ore"])
    ore3      >= 3 iron ore gained during find_iron (as scripts/e2e_report.py)
    pickaxe   iron pickaxe (iron_pickaxe in first_obtained, or furthest stage find_diamond)
    died      end_reason == "died"
Contrasts are paired differences over the same seeds, each with a 95% interval from 20,000
bootstrap resamples of the seeds (numpy RandomState(0)), plus P(diff <= 0):
    weights at K2      BC x K2 - PPO x K2
    weights at K3      BC x K3 - PPO x K3
    controller at PPO  PPO x K3 - PPO x K2
    controller at BC   BC x K3 - BC x K2
    interaction        (BC x K3 - BC x K2) - (PPO x K3 - PPO x K2)
"""

import argparse
import csv
import json
import os

import numpy as np

FIRST_SEED = 600
LAST_SEED = 699
METRICS = (("reached", "reached find_iron"), ("ore1", ">= 1 iron ore in find_iron"),
           ("ore3", "3 iron ore in find_iron"), ("pickaxe", "iron pickaxe"), ("died", "died"))
CELLS = (("ppo_v2", "PPO x K2"), ("ppo_v3", "PPO x K3"), ("bc_v2", "BC x K2"), ("bc_v3", "BC x K3"))
CONTRASTS = (
    ("weights at K2 (BC - PPO)", {"bc_v2": 1, "ppo_v2": -1}),
    ("weights at K3 (BC - PPO)", {"bc_v3": 1, "ppo_v3": -1}),
    ("controller at PPO (K3 - K2)", {"ppo_v3": 1, "ppo_v2": -1}),
    ("controller at BC (K3 - K2)", {"bc_v3": 1, "bc_v2": -1}),
    ("interaction", {"bc_v3": 1, "bc_v2": -1, "ppo_v3": -1, "ppo_v2": 1}),
)


def episode(r):
    entered = json.loads(r["stage_entered_at"])
    first = json.loads(r["first_obtained"])
    gained = json.loads(r["stage_gained"]).get("find_iron", {}) if r.get("stage_gained") else {}
    ore = gained.get("iron_ore", 0)
    return {
        "reached": int("find_iron" in entered),
        "ore1": int(ore >= 1),
        "ore3": int(ore >= 3),
        "pickaxe": int("iron_pickaxe" in first or r["furthest_stage"] == "find_diamond"),
        "died": int(r["end_reason"] == "died"),
    }


def load(paths):
    eps, present = {}, []
    for path in paths:
        if not os.path.exists(path):
            continue
        present.append(path)
        for r in csv.DictReader(open(path, newline="")):
            seed = int(r["seed"])
            if seed in eps:
                raise SystemExit("seed {} appears twice in one cell ({})".format(seed, path))
            eps[seed] = episode(r)
    return eps, present


def prefix(cells):
    seeds = []
    for s in range(FIRST_SEED, LAST_SEED + 1):
        if not all(s in c for c in cells):
            break
        seeds.append(s)
    return seeds


def bootstrap(d, resamples=20000, seed=0):
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(d), size=(resamples, len(d)))
    means = d[idx].mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5), float((means <= 0).mean())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key, label in CELLS:
        p.add_argument("--" + key.replace("_", "-"), required=True, help="CSV[,CSV...] for " + label)
    args = p.parse_args(argv)

    data = {}
    for key, label in CELLS:
        eps, present = load(getattr(args, key).split(","))
        data[key] = eps
        print("{:9s} {:3d} episodes from {}".format(label, len(eps), ", ".join(present) or "<no files>"))
    seeds = prefix([data[k] for k, _ in CELLS])
    print()
    if not seeds:
        print("seed prefix: none (seed {} is not in all four cells); nothing to compare".format(FIRST_SEED))
        return 1
    later = sorted(set().union(*[set(data[k]) for k, _ in CELLS]) - set(seeds))
    print("seed prefix: {} seeds, {}-{} (complete in all four cells); left out: {}".format(
        len(seeds), seeds[0], seeds[-1], "{} seeds".format(len(later)) if later else "none"))

    x = {k: {m: np.array([data[k][s][m] for s in seeds], dtype=float) for m, _ in METRICS} for k, _ in CELLS}
    print("\n| metric | " + " | ".join(label for _, label in CELLS) + " |")
    print("|---|" + "---|" * len(CELLS))
    for m, name in METRICS:
        print("| {} | ".format(name) + " | ".join(
            "{:.0f}/{} ({:.2f})".format(x[k][m].sum(), len(seeds), x[k][m].mean()) for k, _ in CELLS) + " |")

    print("\nPaired differences over the same {} seeds (95% bootstrap interval, P(diff <= 0)):".format(len(seeds)))
    print("\n| metric | " + " | ".join(c for c, _ in CONTRASTS) + " |")
    print("|---|" + "---|" * len(CONTRASTS))
    for m, name in METRICS:
        cols = []
        for _, w in CONTRASTS:
            d = sum(coef * x[k][m] for k, coef in w.items())
            lo, hi, ple = bootstrap(d)
            cols.append("{:+.3f} ({:+.3f}, {:+.3f}) P={:.3f}".format(d.mean(), lo, hi, ple))
        print("| {} | ".format(name) + " | ".join(cols) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
