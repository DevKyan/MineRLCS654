# Find iron policy x controller, seeds 600–699

[← Back to Results](RESULTS.md)

Output of `scripts/compare_2x2.py` (needs numpy), run on 2026-12-05 on the four CSVs in
`staged_agent/results/`. The report's table *Find iron policy inside the full agent* is the K3
column pair.

**Design.** Find iron policy {macro PPO 200k, BC `iron_all`} x controller {K2, K3}, 100 seeds each,
paired by seed. Everything else is equal: chop `bc_all_s2_e6.pth`, relaxed chop target off, no find
diamond policy. Stated confounds: the harness changes together with the controller between the K2
and K3 columns, the cells ran on different dates, and the PPO cells were seen before the BC cells
were planned.

| cell | CSV |
|---|---|
| PPO x K2 | `cmp600_v2.csv` |
| PPO x K3 | `cmp600_v3.csv` |
| BC x K2 | `cmpbc600_v2.csv` |
| BC x K3 | `cmpbc600_v3.csv` |

The counts below are recomputed from these CSVs (from `staged_agent/`) by
`python scripts/iron_counts.py results/cmp*600_v*.csv` and, for reached find iron,
`python compare_results.py results/cmp*600_v*.csv`. The whole report, intervals included, is recomputed by

    python scripts/compare_2x2.py --ppo-v2 results/cmp600_v2.csv --ppo-v3 results/cmp600_v3.csv \
        --bc-v2 results/cmpbc600_v2.csv --bc-v3 results/cmpbc600_v3.csv

**Re-running a K3 cell.** In `staged_agent/run_agent.py`, set `"CHOP_LOGS_RELAX": []`, then for the
macro PPO cell:

    python run_agent.py test --name cmp600_v3_rerun --start spawn --episodes 100 --seed-start 600 \
        --chop bc:models/bc_all_s2_e6.pth --temperature 1.0 --chop-logs 6 \
        --find-iron macro:models/iron_ppo/iron_ppo/iron_ppo_final.zip --find-diamond none

For the BC cell, use `--find-iron bc:models/iron_all.pth`. Set `CHOP_LOGS_RELAX` back afterwards.
The K2 cells cannot be re-run: the K2 controller is not in this repository. BC samples its actions,
so a re-run gives close, not identical, counts.

## Counts (100 seeds per cell)

| metric | PPO x K2 | PPO x K3 | BC x K2 | BC x K3 |
|---|---|---|---|---|
| reached find iron | 40 | 50 | 40 | 45 |
| ≥ 1 iron ore in find iron | 16 | 27 | 11 | 16 |
| 3 iron ore in find iron | 8 | 17 | 4 | 3 |
| iron pickaxe | 7 | 12 | 4 | 3 |
| died | 28 | 26 | 19 | 23 |

## Paired differences

95% bootstrap interval over the 100 seeds (20,000 resamples), and P(difference ≤ 0).

| metric | policy at K2 (BC − PPO) | policy at K3 (BC − PPO) | controller with PPO (K3 − K2) | controller with BC (K3 − K2) | interaction |
|---|---|---|---|---|---|
| reached find iron | +0.000 (−0.120, +0.130) P=0.531 | −0.050 (−0.150, +0.050) P=0.865 | +0.100 (+0.000, +0.200) P=0.029 | +0.050 (−0.050, +0.160) P=0.203 | −0.050 (−0.190, +0.090) P=0.782 |
| ≥ 1 iron ore in find iron | −0.050 (−0.140, +0.040) P=0.877 | −0.110 (−0.220, +0.000) P=0.978 | +0.110 (+0.020, +0.200) P=0.012 | +0.050 (−0.050, +0.150) P=0.184 | −0.060 (−0.200, +0.080) P=0.820 |
| 3 iron ore in find iron | −0.040 (−0.100, +0.020) P=0.928 | −0.140 (−0.220, −0.060) P=1.000 | +0.090 (+0.010, +0.170) P=0.023 | −0.010 (−0.060, +0.040) P=0.714 | −0.100 (−0.210, +0.010) P=0.973 |
| iron pickaxe | −0.030 (−0.100, +0.030) P=0.859 | −0.090 (−0.170, −0.020) P=0.995 | +0.050 (−0.030, +0.130) P=0.137 | −0.010 (−0.060, +0.040) P=0.714 | −0.060 (−0.160, +0.040) P=0.897 |
| died | −0.090 (−0.190, +0.010) P=0.965 | −0.030 (−0.150, +0.090) P=0.721 | −0.020 (−0.140, +0.100) P=0.650 | +0.040 (−0.070, +0.150) P=0.264 | +0.060 (−0.100, +0.220) P=0.246 |

Negative values in the policy columns favour macro PPO. The report quotes the K3 column with the sign
flipped (PPO − BC): 3 iron ore +14 points (+6 to +22), iron pickaxe +9 (+2 to +17).