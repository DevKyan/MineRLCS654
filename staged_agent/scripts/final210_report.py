"""
Report for one 210-episode run from spawn (the final run, or the DQfD / BC find iron runs on the
same seeds). Read-only: it only reads CSVs.

    python scripts/final210_report.py results/final210.csv [--baseline baselines/full210/results.csv]

Several CSVs (for example the chunks of one run) are read as one run.

Primary (each with a 95% Wilson interval, over all episodes in the files):
reached find_iron, 3 iron ore (episode total, `gained`), iron pickaxe, reached find_diamond,
diamond. Secondary: deaths and controller failures by stage; for episodes that reached
find_diamond, the descent to bedrock (outcome, blocks dug: observations carry no height)
and any diamond. With --baseline (the Original run: seeds 0-209, controller K1, BC find iron,
no find diamond policy), the unpaired rates side by side for the rows that file can give.
Descriptive only: no pass/fail rule.
"""

import argparse
import collections
import csv
import json
import math

REACHED_IRON = ("find_iron", "craft_iron", "find_diamond")
STAGES = ("chop", "craft_wood", "get_stone", "craft_stone", "find_iron", "craft_iron", "find_diamond")


def wilson(k, n):
    if n == 0:
        return float("nan"), float("nan")
    z = 1.96
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def load(paths):
    rows = [r for p in paths for r in csv.DictReader(open(p))]
    seeds = [int(r["seed"]) for r in rows]
    if len(set(seeds)) != len(seeds):
        raise SystemExit("duplicate seeds across the files")
    eps = []
    for r in rows:
        first = json.loads(r["first_obtained"])
        gained = json.loads(r["gained"]) if r.get("gained") else None
        furthest = r["furthest_stage"]
        end = r["end_reason"]
        eps.append({
            "seed": int(r["seed"]),
            "furthest": furthest,
            "end": end,
            "find_iron": furthest in REACHED_IRON,
            "ore3": None if gained is None else gained.get("iron_ore", 0) >= 3,
            "pickaxe": furthest == "find_diamond" or "iron_pickaxe" in first,
            "find_diamond": furthest == "find_diamond",
            "diamond": end == "diamond" or "diamond" in first,
            "died": end == "died",
            "failed_in": end[len("controller failed in "):].split(":")[0]
                         if end.startswith("controller failed in ") else None,
            "fails": json.loads(r["controller_failures"] or "{}"),
            "descent": json.loads(r["descent"]) if r.get("descent") else [],
            "steps": int(r["steps"]),
        })
    return sorted(eps, key=lambda e: e["seed"])


def rate(eps, key):
    k = sum(bool(e[key]) for e in eps)
    lo, hi = wilson(k, len(eps))
    return k, "{}/{}".format(k, len(eps)), "{:.1%} ({:.1%}–{:.1%})".format(k / len(eps), lo, hi)


PRIMARY = [("reached find_iron", "find_iron"), ("3 iron ore", "ore3"), ("iron pickaxe", "pickaxe"),
           ("reached find_diamond", "find_diamond"), ("diamond", "diamond")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--baseline")
    a = ap.parse_args()
    eps = load(a.csvs)
    n = len(eps)
    seeds = [e["seed"] for e in eps]
    print("## {}: {} episodes, seeds {}-{}".format(", ".join(a.csvs), n, min(seeds), max(seeds)))
    print()
    print("| | episodes | share (95% Wilson interval) |")
    print("|---|---|---|")
    for name, key in PRIMARY:
        if any(e[key] is None for e in eps):
            print("| {} | n/a (no gained column) | |".format(name))
            continue
        _, kn, s = rate(eps, key)
        print("| {} | {} | {} |".format(name, kn, s))
    print()

    print("Secondary: deaths (by furthest stage) and controller failures")
    _, kn, s = rate(eps, "died")
    print("  died: {}  {}".format(kn, s))
    ended = collections.Counter(e["failed_in"] for e in eps if e["failed_in"])
    total = collections.Counter()
    for e in eps:
        for st, k in e["fails"].items():
            total[st] += k
    died = collections.Counter(e["furthest"] for e in eps if e["died"])
    print("  {:<13} {:>5} {:>22} {:>24}".format("stage", "died", "ended by ctrl failure", "ctrl failures (all tries)"))
    for st in STAGES:
        if died[st] or ended[st] or total[st]:
            print("  {:<13} {:>5} {:>22} {:>24}".format(st, died[st], ended[st], total[st]))
    print()

    fd = [e for e in eps if e["find_diamond"]]
    print("Episodes that reached find_diamond: {}".format(len(fd)))
    # Display only (no rate depends on it). The descent's block count is the inventory change,
    # so a death on the way down (outcome "episode ended") empties the inventory and reads
    # negative; and a stall the shuffle does not fix is recorded as "bedrock" even when
    # nothing was dug, so a 0-block "bedrock" is not evidence of depth.
    def descent_kind(e):
        if not e["descent"]:
            return "no descent recorded"
        d = e["descent"][0]
        if d[2] == "episode ended":
            return "died during descent"
        if d[2] == "bedrock" and d[3] == 0:
            return "stalled, 0 blocks dug (depth unknown)"
        return {"bedrock": "dug to an unbreakable floor"}.get(d[2], d[2])

    for e in fd:
        kind = descent_kind(e)
        d = e["descent"][0] if e["descent"] else None
        if d is None:
            desc = kind
        elif kind == "died during descent":
            desc = "{} after {} steps".format(kind, d[1] - d[0])
        elif kind.startswith("stalled"):
            desc = "{}, after {} steps".format(kind, d[1] - d[0])
        else:
            desc = "{}: {} blocks in {} steps, {} shuffles".format(kind, d[3], d[1] - d[0], d[4])
        print("  seed {:>4}: {}; end: {}; diamond: {}".format(e["seed"], desc, e["end"], "yes" if e["diamond"] else "no"))
    out = collections.Counter(descent_kind(e) for e in fd)
    print("  descents:", ", ".join("{} {}".format(k, n) for n, k in sorted(((n, k) for k, n in out.items()), reverse=True)))
    dug = sorted(e["descent"][0][3] for e in fd if descent_kind(e) == "dug to an unbreakable floor")
    if dug:
        print("  blocks dug (unbreakable floor): {}–{}, median {} (no height in observations: "
              "short descents may have started deep or stopped early)".format(dug[0], dug[-1], dug[len(dug) // 2]))
    print()

    print("How episodes ended:")
    for (s, end), k in collections.Counter((e["furthest"], e["end"]) for e in eps).most_common():
        print("  {:>3}  {:<13} {}".format(k, s, end))
    print()

    if a.baseline:
        base = load([a.baseline])
        print("## Unpaired: this run vs original full210 (different seeds, policies and code; not a test)")
        print()
        print("| | this run | full210 |")
        print("|---|---|---|")
        for name, key in PRIMARY + [("died", "died")]:
            if any(e[key] is None for e in base):
                print("| {} | {} | n/a |".format(name, rate(eps, key)[2]))
            else:
                print("| {} | {} | {} |".format(name, rate(eps, key)[2], rate(base, key)[2]))
        print()


if __name__ == "__main__":
    main()
