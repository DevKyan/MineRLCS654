"""
Iron ore, iron pickaxe and death counts per results CSV (standard library only).

    python scripts/iron_counts.py results/cmpbc600_v3.csv results/cmp600_v3.csv

Columns: episodes; >= 1 and >= 3 iron ore gained during find iron (`stage_gained`);
>= 3 iron ore over the whole episode (`gained`, as in final210_report.py); iron
pickaxes; deaths. CSVs without these columns show "-".
"""

import csv
import json
import sys


def counts(path):
    rows = list(csv.DictReader(open(path, newline="")))
    has = "stage_gained" in rows[0] and "gained" in rows[0]

    def n_where(test):
        return sum(1 for r in rows if test(r)) if has else "-"

    def fi_ore(r):
        return json.loads(r["stage_gained"] or "{}").get("find_iron", {}).get("iron_ore", 0)

    def gained(r, item):
        return json.loads(r["gained"] or "{}").get(item, 0)

    return (
        len(rows),
        n_where(lambda r: fi_ore(r) >= 1),
        n_where(lambda r: fi_ore(r) >= 3),
        n_where(lambda r: gained(r, "iron_ore") >= 3),
        n_where(lambda r: gained(r, "iron_pickaxe") > 0),
        sum(1 for r in rows if r["end_reason"] == "died"),
    )


ROW = "{:<40} {:>8} {:>16} {:>16} {:>16} {:>12} {:>6}"


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    print(ROW.format("csv", "episodes", ">=1 ore in f_i", ">=3 ore in f_i", ">=3 ore episode", "iron pickaxe", "died"))
    for path in sys.argv[1:]:
        print(ROW.format(path, *counts(path)))


if __name__ == "__main__":
    main()