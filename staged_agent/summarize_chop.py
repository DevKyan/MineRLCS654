"""Summarize chop-stage success from run_agent.py test CSVs, with 95% Wilson intervals.
Reports per label: episodes reaching craft_wood, episodes with zero logs, median steps to chop.
    python summarize_chop.py label=results/a.csv,results/b.csv label2=results/c.csv"""
import csv, json, math, sys, statistics

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

# usage: python summarize_chop.py label=file1.csv,file2.csv label2=file3.csv
for arg in sys.argv[1:]:
    label, files = arg.split("=")
    rows = []
    for f in files.split(","):
        rows += list(csv.DictReader(open(f)))
    n = len(rows)
    ok = zero = 0
    times = []
    for r in rows:
        se = json.loads(r["stage_entered_at"])
        fo = json.loads(r["first_obtained"])
        if "craft_wood" in se:
            ok += 1
            times.append(se["craft_wood"])
        if "log" not in fo:
            zero += 1
    lo, hi = wilson(ok, n)
    zlo, zhi = wilson(zero, n)
    print("{:<18} n={:<3} chop ok {:>3}/{} ({:.0%}, CI {:.0%}-{:.0%}) | zero-log {:>3}/{} ({:.0%}, CI {:.0%}-{:.0%}) | median steps to chop ok {}".format(
        label, n, ok, n, ok / n, lo, hi, zero, n, zero / n, zlo, zhi,
        int(statistics.median(times)) if times else "-"))
