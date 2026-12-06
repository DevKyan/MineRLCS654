# 2x2 report: find_iron weights x controller (seeds 600–699)

[← Back to README](../README.md)

**Archived output.** The comparison arms (`compare/arm_v2`, `compare/arm_v3k`), the queue and report
scripts and the cell CSVs named below are kept privately with the other experiment scripts; the
numbers here come from them. Paths below are relative to `staged_agent/` on the build machine.

Generated 2026-12-05, offline, from the result CSVs. The command is
the report line logged by `scripts/queue_cmp2x2.sh` at the end of its run (2026-12-05 05:20:45).
Run from `staged_agent/` with the `minerl-2021-py37` env's python. Pre-registration:
`staged_agent/COMPARE_PLAN.md` (2x2 section; lab notebook, quoted in [PREREGISTRATION.md](PREREGISTRATION.md)). The output below is unedited.

```
python scripts/compare_2x2.py --ppo-v2 compare/arm_v2/results/cmp600_v2.csv --ppo-v3 results/cmp600_v3.csv --bc-v2 compare/arm_v2/results/cmpbc600_v2.csv --bc-v3 compare/arm_v3k/results/cmpbc600_v3.csv
```

The chunk CSVs (`_a`..`_d`) named in the queue's logged command were merged into one CSV per cell
(2026-12-06; merge manifest with sha256 of every chunk kept privately with the CSVs). The command above uses the merged files and gives the same
output, except that each `episodes from` line names the merged file instead of the four chunks.

Output:

```
PPO x K2  100 episodes from compare/arm_v2/results/cmp600_v2_a.csv, compare/arm_v2/results/cmp600_v2_b.csv, compare/arm_v2/results/cmp600_v2_c.csv, compare/arm_v2/results/cmp600_v2_d.csv
PPO x K3  100 episodes from results/cmp600_v3_a.csv, results/cmp600_v3_b.csv, results/cmp600_v3_c.csv, results/cmp600_v3_d.csv
BC x K2   100 episodes from compare/arm_v2/results/cmpbc600_v2_a.csv, compare/arm_v2/results/cmpbc600_v2_b.csv, compare/arm_v2/results/cmpbc600_v2_c.csv, compare/arm_v2/results/cmpbc600_v2_d.csv
BC x K3   100 episodes from compare/arm_v3k/results/cmpbc600_v3_a.csv, compare/arm_v3k/results/cmpbc600_v3_b.csv, compare/arm_v3k/results/cmpbc600_v3_c.csv, compare/arm_v3k/results/cmpbc600_v3_d.csv

seed prefix: 100 seeds, 600-699 (complete in all four cells); left out: none

| metric | PPO x K2 | PPO x K3 | BC x K2 | BC x K3 |
|---|---|---|---|---|
| reached find_iron | 40/100 (0.40) | 50/100 (0.50) | 40/100 (0.40) | 45/100 (0.45) |
| >= 1 iron ore in find_iron | 16/100 (0.16) | 27/100 (0.27) | 11/100 (0.11) | 16/100 (0.16) |
| 3 iron ore in find_iron | 8/100 (0.08) | 17/100 (0.17) | 4/100 (0.04) | 3/100 (0.03) |
| iron pickaxe | 7/100 (0.07) | 12/100 (0.12) | 4/100 (0.04) | 3/100 (0.03) |
| died | 28/100 (0.28) | 26/100 (0.26) | 19/100 (0.19) | 23/100 (0.23) |

Paired differences over the same 100 seeds (95% bootstrap interval, P(diff <= 0)):

| metric | weights at K2 (BC - PPO) | weights at K3 (BC - PPO) | controller at PPO (K3 - K2) | controller at BC (K3 - K2) | interaction |
|---|---|---|---|---|---|
| reached find_iron | +0.000 (-0.120, +0.130) P=0.531 | -0.050 (-0.150, +0.050) P=0.865 | +0.100 (+0.000, +0.200) P=0.029 | +0.050 (-0.050, +0.160) P=0.203 | -0.050 (-0.190, +0.090) P=0.782 |
| >= 1 iron ore in find_iron | -0.050 (-0.140, +0.040) P=0.877 | -0.110 (-0.220, +0.000) P=0.978 | +0.110 (+0.020, +0.200) P=0.012 | +0.050 (-0.050, +0.150) P=0.184 | -0.060 (-0.200, +0.080) P=0.820 |
| 3 iron ore in find_iron | -0.040 (-0.100, +0.020) P=0.928 | -0.140 (-0.220, -0.060) P=1.000 | +0.090 (+0.010, +0.170) P=0.023 | -0.010 (-0.060, +0.040) P=0.714 | -0.100 (-0.210, +0.010) P=0.973 |
| iron pickaxe | -0.030 (-0.100, +0.030) P=0.859 | -0.090 (-0.170, -0.020) P=0.995 | +0.050 (-0.030, +0.130) P=0.137 | -0.010 (-0.060, +0.040) P=0.714 | -0.060 (-0.160, +0.040) P=0.897 |
| died | -0.090 (-0.190, +0.010) P=0.965 | -0.030 (-0.150, +0.090) P=0.721 | -0.020 (-0.140, +0.100) P=0.650 | +0.040 (-0.070, +0.150) P=0.264 | +0.060 (-0.100, +0.220) P=0.246 |
```
