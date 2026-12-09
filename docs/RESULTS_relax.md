# Relaxed chop target, K3 cells, seeds 600–699

[← Back to Results](RESULTS.md)

Output of `scripts/compare_relax.py` (needs numpy), saved on 2026-12-06 from the CSVs in
`staged_agent/results/`. Exploratory: one factor, no pass/fail rule set in advance.

**Design.** The two K3 cells of the find iron x controller comparison ([RESULTS_2x2.md](RESULTS_2x2.md)),
which ran with the relaxed chop target off, were run again with it on. Relaxed on means the chop
target drops from 6 logs to 5 at chop step 2,500 and to 4 at 3,500 within each chop visit, as in the
final run; off keeps it at 6. Paired by seed, 100 seeds per cell.

| cell | off | on |
|---|---|---|
| macro PPO 200k x K3 | `cmp600_v3.csv` | `relax600_ppo_k3.csv` |
| BC `iron_all` x K3 | `cmpbc600_v3.csv` | `relax600_bc_k3.csv` |

The counts are recomputed (from `staged_agent/`) by
`python scripts/iron_counts.py results/cmp*600_v3.csv results/relax600_*.csv` and, for the reached
rows, `python compare_results.py results/cmp*600_v3.csv results/relax600_*.csv`. The whole report, intervals
included, is recomputed by

    python scripts/compare_relax.py --ppo-off results/cmp600_v3.csv --ppo-on results/relax600_ppo_k3.csv \
        --bc-off results/cmpbc600_v3.csv --bc-on results/relax600_bc_k3.csv

**Re-running.** The "on" cells use the default `CHOP_LOGS_RELAX` in `staged_agent/run_agent.py` and the
same command as the K3 cells in [RESULTS_2x2.md](RESULTS_2x2.md); the "off" cells need
`"CHOP_LOGS_RELAX": []`.

## Macro PPO 200k x K3: on − off

95% bootstrap interval over the 100 seeds (20,000 resamples), P(difference ≤ 0), and the number of
seeds where on did better / worse than off.

| metric | off | on | on − off (95% interval) | P(diff ≤ 0) | seeds better / worse |
|---|---|---|---|---|---|
| chop success (reached craft wood) | 53 | 60 | +0.070 (−0.030, +0.170) | 0.111 | 18 / 11 |
| reached find iron | 50 | 55 | +0.050 (−0.050, +0.150) | 0.192 | 16 / 11 |
| ≥ 1 iron ore in find iron | 27 | 25 | −0.020 (−0.130, +0.090) | 0.667 | 16 / 18 |
| 3 iron ore in find iron | 17 | 11 | −0.060 (−0.150, +0.040) | 0.911 | 9 / 15 |
| iron pickaxe | 12 | 10 | −0.020 (−0.110, +0.070) | 0.713 | 9 / 11 |
| died | 26 | 29 | +0.030 (−0.090, +0.150) | 0.343 | 20 / 17 |

## BC `iron_all` x K3: on − off

| metric | off | on | on − off (95% interval) | P(diff ≤ 0) | seeds better / worse |
|---|---|---|---|---|---|
| chop success (reached craft wood) | 51 | 63 | +0.120 (+0.020, +0.220) | 0.008 | 19 / 7 |
| reached find iron | 45 | 55 | +0.100 (−0.020, +0.220) | 0.054 | 23 / 13 |
| ≥ 1 iron ore in find iron | 16 | 23 | +0.070 (−0.040, +0.180) | 0.132 | 21 / 14 |
| 3 iron ore in find iron | 3 | 11 | +0.080 (+0.010, +0.150) | 0.016 | 11 / 3 |
| iron pickaxe | 3 | 7 | +0.040 (−0.020, +0.100) | 0.127 | 7 / 3 |
| died | 23 | 29 | +0.060 (−0.060, +0.170) | 0.173 | 20 / 14 |

For died, "better" means more deaths; deaths are reported, not compared.