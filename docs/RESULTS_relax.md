# Relax-ON ablation of the K3 cells (ablation, exploratory)

[← Back to README](../README.md)

**Archived output.** The comparison arms (`compare/arm_v2`, `compare/arm_v3k`), the queue and report
scripts and the cell CSVs named below are kept privately with the other experiment scripts; the
numbers here come from them. Paths below are relative to `staged_agent/` on the build machine.

**Ablation, exploratory.** One factor (chop relax) on the two K3 cells of the 2x2, seeds 600–699,
paired by seed. It does not replace the 2x2: every 2x2 cell ran with relax **off**. Report-only, no
pass/fail rule. Pre-registration: `staged_agent/COMPARE_PLAN.md`, *Relax-ON ablation of the K3
cells* (2026-12-05; lab notebook, quoted in [PREREGISTRATION.md](PREREGISTRATION.md)).

| cell | relax | CSVs |
|---|---|---|
| PPO 200k x K3 | OFF | `results/cmp600_v3_{a..d}.csv` (the 2x2 cell) |
| PPO 200k x K3 | ON | `results/relax600_ppo_k3_{a..d}.csv` |
| BC iron_all x K3 | OFF | `compare/arm_v3k/results/cmpbc600_v3_{a..d}.csv` (the 2x2 cell) |
| BC iron_all x K3 | ON | `results/relax600_bc_k3_{a..d}.csv` |

Relax on means `CHOP_LOGS_RELAX = [(2500, 5), (3500, 4)]` (the chop log target drops to 5 at chop
step 2,500 and to 4 at 3,500 within each chop visit), as in final210 and e2e. Relax off keeps the
target at 6 for the whole chop stage.

The command is the report line logged by `scripts/queue_cmp2x2_relax.sh` at the end of its run.
Run from `staged_agent/` with the `minerl-2021-py37` env's python. The output below is the report
saved on 2026-12-06, unedited; re-running the logged command on the chunk CSVs gave byte-identical
output.

```
python scripts/compare_relax.py --ppo-off results/cmp600_v3.csv --ppo-on results/relax600_ppo_k3.csv --bc-off compare/arm_v3k/results/cmpbc600_v3.csv --bc-on results/relax600_bc_k3.csv
```

The chunk CSVs (`_a`..`_d`) named in the queue's logged command were merged into one CSV per cell
(2026-12-06; merge manifest with sha256 in [`staged_agent/results/README.md`](../staged_agent/results/README.md)). The command above uses the merged files and gives the same
output, except that each `episodes from` line names the merged file instead of the four chunks.

Output:

```
# Relax-ON ablation, K3 cells (report-only; paired by seed, 20,000 bootstrap resamples, RandomState(0))

PPO 200k x K3     OFF 100 episodes from results/cmp600_v3_a.csv, results/cmp600_v3_b.csv, results/cmp600_v3_c.csv, results/cmp600_v3_d.csv
PPO 200k x K3     ON  100 episodes from results/relax600_ppo_k3_a.csv, results/relax600_ppo_k3_b.csv, results/relax600_ppo_k3_c.csv, results/relax600_ppo_k3_d.csv
BC iron_all x K3  OFF 100 episodes from compare/arm_v3k/results/cmpbc600_v3_a.csv, compare/arm_v3k/results/cmpbc600_v3_b.csv, compare/arm_v3k/results/cmpbc600_v3_c.csv, compare/arm_v3k/results/cmpbc600_v3_d.csv
BC iron_all x K3  ON  100 episodes from results/relax600_bc_k3_a.csv, results/relax600_bc_k3_b.csv, results/relax600_bc_k3_c.csv, results/relax600_bc_k3_d.csv

## PPO 200k x K3: relax ON - OFF

seed prefix: 100 seeds, 600-699 (in both cells); left out: none

| metric | OFF | ON | ON - OFF (95% bootstrap) | P(diff <= 0) | seeds ON>OFF / ON<OFF |
|---|---|---|---|---|---|
| reached find_iron | 50/100 (0.50) | 55/100 (0.55) | +0.050 (-0.050, +0.150) | 0.192 | 16 / 11 |
| >= 1 iron ore in find_iron | 27/100 (0.27) | 25/100 (0.25) | -0.020 (-0.130, +0.090) | 0.667 | 16 / 18 |
| 3 iron ore in find_iron | 17/100 (0.17) | 11/100 (0.11) | -0.060 (-0.150, +0.040) | 0.911 | 9 / 15 |
| iron pickaxe | 12/100 (0.12) | 10/100 (0.10) | -0.020 (-0.110, +0.070) | 0.713 | 9 / 11 |
| chop success (reached craft_wood) | 53/100 (0.53) | 60/100 (0.60) | +0.070 (-0.030, +0.170) | 0.111 | 18 / 11 |
| died (descriptive) | 26/100 (0.26) | 29/100 (0.29) | +0.030 (-0.090, +0.150) | 0.343 | 20 / 17 |

Last stage reached (furthest_stage), share of the 100 seeds:

| furthest stage | OFF | ON |
|---|---|---|
| chop | 47 (0.47) | 40 (0.40) |
| craft_wood | 0 (0.00) | 1 (0.01) |
| get_stone | 3 (0.03) | 3 (0.03) |
| craft_stone | 0 (0.00) | 1 (0.01) |
| find_iron | 32 (0.32) | 44 (0.44) |
| craft_iron | 6 (0.06) | 1 (0.01) |
| find_diamond | 12 (0.12) | 10 (0.10) |

## BC iron_all x K3: relax ON - OFF

seed prefix: 100 seeds, 600-699 (in both cells); left out: none

| metric | OFF | ON | ON - OFF (95% bootstrap) | P(diff <= 0) | seeds ON>OFF / ON<OFF |
|---|---|---|---|---|---|
| reached find_iron | 45/100 (0.45) | 55/100 (0.55) | +0.100 (-0.020, +0.220) | 0.054 | 23 / 13 |
| >= 1 iron ore in find_iron | 16/100 (0.16) | 23/100 (0.23) | +0.070 (-0.040, +0.180) | 0.132 | 21 / 14 |
| 3 iron ore in find_iron | 3/100 (0.03) | 11/100 (0.11) | +0.080 (+0.010, +0.150) | 0.016 | 11 / 3 |
| iron pickaxe | 3/100 (0.03) | 7/100 (0.07) | +0.040 (-0.020, +0.100) | 0.127 | 7 / 3 |
| chop success (reached craft_wood) | 51/100 (0.51) | 63/100 (0.63) | +0.120 (+0.020, +0.220) | 0.008 | 19 / 7 |
| died (descriptive) | 23/100 (0.23) | 29/100 (0.29) | +0.060 (-0.060, +0.170) | 0.173 | 20 / 14 |

Last stage reached (furthest_stage), share of the 100 seeds:

| furthest stage | OFF | ON |
|---|---|---|
| chop | 49 (0.49) | 37 (0.37) |
| craft_wood | 0 (0.00) | 0 (0.00) |
| get_stone | 4 (0.04) | 8 (0.08) |
| craft_stone | 2 (0.02) | 0 (0.00) |
| find_iron | 42 (0.42) | 44 (0.44) |
| craft_iron | 0 (0.00) | 4 (0.04) |
| find_diamond | 3 (0.03) | 7 (0.07) |
```
