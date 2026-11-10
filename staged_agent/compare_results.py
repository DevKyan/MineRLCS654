"""
Compare evaluation CSVs from `run_agent.py test`, side by side.

    python compare_results.py results/stock_bc.csv results/chop_treechop.csv results/chop_all.csv

Runs on the same seeds are directly comparable. The +/- is the standard error of the
mean reward; differences smaller than about twice that are not reliable.
"""

import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import stages


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["reward"] = float(r["reward"])
        for key in ("stage_entered_at", "log_gain_steps", "controller_failures"):
            r[key] = json.loads(r[key])
    return rows


def summarize(rows):
    n = len(rows)
    rewards = [r["reward"] for r in rows]
    gaps = [b - a for r in rows for a, b in zip(r["log_gain_steps"], r["log_gain_steps"][1:])]
    out = {
        "episodes": str(n),
        "mean reward": "{:.1f} +/- {:.1f}".format(
            statistics.mean(rewards), statistics.stdev(rewards) / n ** 0.5 if n > 1 else 0.0),
    }
    for stage in stages.ORDER:
        out["reached " + stage] = "{:.0%}".format(sum(stage in r["stage_entered_at"] for r in rows) / n)
    out["diamond"] = "{:.0%}".format(sum(r["end_reason"] == "diamond" for r in rows) / n)
    out["steps between logs (median)"] = str(int(statistics.median(gaps))) if gaps else "-"
    return out


def main(paths):
    if not paths:
        sys.exit(__doc__)
    names = [Path(p).stem for p in paths]
    loaded = [load(p) for p in paths]
    columns = [summarize(rows) for rows in loaded]
    width = max(14, max(len(n) for n in names) + 2)
    print("{:<30}".format("") + "".join("{:>{w}}".format(n, w=width) for n in names))
    for key in columns[0]:
        print("{:<30}".format(key) + "".join("{:>{w}}".format(c[key], w=width) for c in columns))
    for name, rows in zip(names, loaded):
        print("\n{} - how episodes ended:".format(name))
        for reason, count in Counter(r["end_reason"] for r in rows).most_common(4):
            print("  {:>3}  {}".format(count, reason))


if __name__ == "__main__":
    main(sys.argv[1:])
