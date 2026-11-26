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

# Blocks the agent can mine underground that show up in the inventory
# (stone = granite / diorite / andesite; gravel and sand are not observed).
MINED_ITEMS = ("cobblestone", "stone", "dirt", "coal", "iron_ore")


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["reward"] = float(r["reward"])
        for key in ("stage_entered_at", "log_gain_steps", "controller_failures"):
            r[key] = json.loads(r[key])
        for key in ("stage_steps", "stage_gained", "water", "table_place", "drop_in", "descent"):    # not in older CSVs
            r[key] = json.loads(r[key]) if r.get(key) else None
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

    # find_iron rates over all episodes' find_iron steps (deaths included).
    timed = [r for r in rows if r["stage_steps"] is not None]
    steps = sum(r["stage_steps"].get("find_iron", 0) for r in timed)
    gains = [r["stage_gained"].get("find_iron", {}) for r in timed]
    blocks = sum(g.get(item, 0) for g in gains for item in MINED_ITEMS)
    ore = sum(g.get("iron_ore", 0) for g in gains)
    out["find_iron steps (total)"] = str(steps) if steps else "-"
    out["find_iron blocks / 1000 steps"] = "{:.1f}".format(1000 * blocks / steps) if steps else "-"
    out["find_iron iron ore / 1000 steps"] = "{:.2f}".format(1000 * ore / steps) if steps else "-"

    # Digging for stone: failures, and how many of them collected nothing at all.
    dug = [r for r in rows if "get_stone" in r["stage_entered_at"]]
    failed = [r for r in dug if "in get_stone" in r["end_reason"]]
    empty = [r for r in failed if r["stage_gained"] is not None and not r["stage_gained"].get("get_stone")]
    out["get_stone failed / reached"] = "{}/{}".format(len(failed), len(dug)) if dug else "-"
    out["  ...of which gained nothing"] = str(len(empty)) if failed and timed else "-"

    # Water checks (CSVs from before the water check have none).
    checked = [r for r in rows if r["water"] is not None]
    wet = [r for r in checked if any(c[3] for c in r["water"]["checks"])]
    escapes = Counter(e[2] for r in checked for e in r["water"]["escapes"])
    out["episodes that met water"] = "{}/{}".format(len(wet), len(checked)) if checked else "-"
    out["water escapes: land / gave up"] = "{}/{}".format(escapes["land"], escapes["gave up"]) if checked else "-"

    # Where craft_wood put the table (CSVs from before place_after_chop have none).
    placed = [t for r in rows if r["table_place"] for t in r["table_place"]]
    known = [r for r in rows if r["table_place"] is not None]
    where = Counter(t[1] for t in placed)
    front = [t for t in placed if t[1] == "front"]
    out["chop table: front/below/fail"] = "{}/{}/{}".format(
        where["front"], where["below"], where["failed"]) if known else "-"
    out["  ...front, 1st direction"] = str(sum(t[2] == 1 for t in front)) if known else "-"
    out["  ...front, taken back"] = "{}/{}".format(
        sum(len(t) > 3 and t[3] is True for t in front), len(front)) if known else "-"

    # Shuffles into the hole after a stall (CSVs from before drop_in have none).
    shuffles = [d for r in rows if r["drop_in"] for d in r["drop_in"]]
    tried = [r for r in rows if r["drop_in"] is not None]
    out["drop-ins: in / tried"] = "{}/{}".format(
        sum(d[2] == "in" for d in shuffles), len(shuffles)) if tried else "-"

    # Digging down to bedrock at the start of find_diamond (CSVs from before dig_to_bedrock have none).
    descents = [d for r in rows if r["descent"] for d in r["descent"]]
    known = [r for r in rows if r["descent"] is not None]
    ends = Counter(d[2] for d in descents)
    out["descent: bedrock/limit/ended"] = "{}/{}/{}".format(
        ends["bedrock"], ends["step limit"], ends["episode ended"]) if known else "-"
    out["  ...blocks dug (median)"] = str(int(statistics.median(d[3] for d in descents))) if descents else "-"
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
