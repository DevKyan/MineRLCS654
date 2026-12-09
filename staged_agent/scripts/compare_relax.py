"""
Relax-ON ablation of the K3 cells (COMPARE_PLAN.md, "Relax-ON ablation of the K3 cells",
pre-registered 2026-12-05). Paired comparison relax ON - relax OFF, per find_iron weights row
(PPO 200k, BC iron_all), seeds 600-699. Read-only: it only reads result CSVs.

    python scripts/compare_relax.py \
        --ppo-off results/cmp600_v3_a.csv,... \
        --ppo-on  results/relax600_ppo_k3_a.csv,... \
        --bc-off  compare/arm_v3k/results/cmpbc600_v3_a.csv,... \
        --bc-on   results/relax600_bc_k3_a.csv,...

Seed-prefix rule (per row): the seeds used are 600, 601, ... up to the first seed missing from
either the OFF or the ON cell of that row; later seeds are left out. A row with no seeds is
reported as not run. Missing CSV files are allowed (a chunk that never ran) and the files present
are listed.

Per seed and cell (definitions 1-4 as scripts/compare_2x2.py):
    reached   reached find_iron (find_iron in stage_entered_at)
    ore1      >= 1 iron ore gained during find_iron (stage_gained["find_iron"]["iron_ore"])
    ore3      >= 3 iron ore gained during find_iron
    pickaxe   iron pickaxe (iron_pickaxe in first_obtained, or furthest stage find_diamond)
    chop      chop success = reached craft_wood (craft_wood in stage_entered_at)
    died      end_reason == "died" (descriptive)
Each metric: rates OFF and ON, and the paired difference ON - OFF over the same seeds with a 95%
interval from 20,000 bootstrap resamples of the seeds (numpy RandomState(0)) and P(diff <= 0).
Also, descriptive: the share of episodes by last stage reached (furthest_stage), OFF vs ON.
Report-only: no pass/fail rule.
"""

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import stages  # noqa: E402  (stage order only)

FIRST_SEED = 600
LAST_SEED = 699
METRICS = (("reached", "reached find_iron"), ("ore1", ">= 1 iron ore in find_iron"),
           ("ore3", "3 iron ore in find_iron"), ("pickaxe", "iron pickaxe"),
           ("chop", "chop success (reached craft_wood)"), ("died", "died (descriptive)"))
ROWS = (("ppo", "PPO 200k x K3"), ("bc", "BC iron_all x K3"))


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
        "chop": int("craft_wood" in entered),
        "died": int(r["end_reason"] == "died"),
        "furthest": r["furthest_stage"],
    }


def load(paths):
    eps, present = {}, []
    for path in paths:
        if not path or not os.path.exists(path):
            continue
        present.append(path)
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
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


def report_row(label, off, on):
    seeds = prefix([off, on])
    print("\n## {}: relax ON - OFF".format(label))
    if not seeds:
        print("\nnot run: seed {} is not in both cells (OFF {} episodes, ON {} episodes)".format(
            FIRST_SEED, len(off), len(on)))
        return
    later = sorted((set(off) | set(on)) - set(seeds))
    print("\nseed prefix: {} seeds, {}-{} (in both cells); left out: {}{}".format(
        len(seeds), seeds[0], seeds[-1], "{} seeds".format(len(later)) if later else "none",
        "  [PARTIAL]" if len(seeds) < LAST_SEED - FIRST_SEED + 1 else ""))
    print("\n| metric | OFF | ON | ON - OFF (95% bootstrap) | P(diff <= 0) | seeds ON>OFF / ON<OFF |")
    print("|---|---|---|---|---|---|")
    n = len(seeds)
    for m, name in METRICS:
        a = np.array([off[s][m] for s in seeds], dtype=float)
        b = np.array([on[s][m] for s in seeds], dtype=float)
        d = b - a
        lo, hi, ple = bootstrap(d)
        print("| {} | {:.0f}/{} ({:.2f}) | {:.0f}/{} ({:.2f}) | {:+.3f} ({:+.3f}, {:+.3f}) | {:.3f} | {} / {} |".format(
            name, a.sum(), n, a.mean(), b.sum(), n, b.mean(), d.mean(), lo, hi, ple,
            int((d > 0).sum()), int((d < 0).sum())))
    print("\nLast stage reached (furthest_stage), share of the {} seeds:".format(n))
    print("\n| furthest stage | OFF | ON |")
    print("|---|---|---|")
    known = list(stages.ORDER)
    extra = sorted(({off[s]["furthest"] for s in seeds} | {on[s]["furthest"] for s in seeds}) - set(known))
    for st in known + extra:
        a = sum(off[s]["furthest"] == st for s in seeds)
        b = sum(on[s]["furthest"] == st for s in seeds)
        print("| {} | {} ({:.2f}) | {} ({:.2f}) |".format(st, a, a / n, b, b / n))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key, label in ROWS:
        p.add_argument("--{}-off".format(key), required=True, help="CSV[,CSV...] for {}, relax OFF".format(label))
        p.add_argument("--{}-on".format(key), required=True, help="CSV[,CSV...] for {}, relax ON".format(label))
    args = p.parse_args(argv)
    print("# Relax-ON ablation, K3 cells (report-only; paired by seed, 20,000 bootstrap resamples, RandomState(0))\n")
    data = {}
    for key, label in ROWS:
        for arm in ("off", "on"):
            eps, present = load(getattr(args, "{}_{}".format(key, arm)).split(","))
            data[key, arm] = eps
            print("{:17s} {:3s} {:3d} episodes from {}".format(label, arm.upper(), len(eps), ", ".join(present) or "<no files>"))
    for key, label in ROWS:
        report_row(label, data[key, "off"], data[key, "on"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
