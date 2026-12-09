# find_iron DQfD Config E (Config D with 6,000 pretraining updates): pre-registered evaluation (seeds 200-249)

## Validity gate (amended before any DQfD evaluation): a seed passes if get_stone, craft_stone and find_iron entry steps are within ±3 of at least one baseline; met if >= 45 of 50 seeds pass and the non-reaching seeds equal the baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240]

- dqfd_e_pretrain: **gate met** (50 of 50 seeds pass; failing []; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_e_final: **gate NOT met** (49 of 50 seeds pass; failing [240]; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236] ≠ baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_d_final: **gate NOT met** (49 of 50 seeds pass; failing [240]; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236] ≠ baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_c_final: **gate NOT met** (49 of 50 seeds pass; failing [240]; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236] ≠ baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_r1_final: **gate NOT met** (49 of 50 seeds pass; failing [240]; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236] ≠ baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_c_pretrain: **gate NOT met** (49 of 50 seeds pass; failing [240]; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236] ≠ baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_d_pretrain: **gate met** (50 of 50 seeds pass; failing []; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])

## Per run (50 episodes)

| run | ≥1 iron ore | ≥3 iron ore | reached find_iron | deaths before / during find_iron |
|---|---|---|---|---|
| random | 18/50 | 6/50 | 40/50 | 10 / 21 |
| bc_iron_all | 24/50 | 7/50 | 40/50 | 10 / 11 |
| ppo_200k | 20/50 | 9/50 | 40/50 | 10 / 9 |
| dqfd_e_pretrain | 6/50 | 4/50 | 40/50 | 10 / 3 |
| dqfd_e_final | 1/50 | 0/50 | 41/50 | 9 / 1 |
| dqfd_d_final | 13/50 | 7/50 | 41/50 | 9 / 4 |
| dqfd_c_final | 9/50 | 1/50 | 41/50 | 9 / 9 |
| dqfd_r1_final | 2/50 | 0/50 | 41/50 | 9 / 1 |
| dqfd_c_pretrain | 9/50 | 5/50 | 41/50 | 9 / 5 |
| dqfd_d_pretrain | 6/50 | 5/50 | 40/50 | 10 / 2 |

Deaths are reported, not compared (DQfD has no hazard guard).

## Paired by seed (difference in share of episodes; 95% bootstrap interval, 20,000 resamples; P(difference ≤ 0))

| comparison | ≥1 iron ore (primary) | ≥3 iron ore | gate |
|---|---|---|---|
| dqfd_e_pretrain − random | -0.24 (-0.38, -0.10), P 1.00 | -0.04 (-0.16, +0.06), P 0.82 | gate met |
| dqfd_e_pretrain − bc_iron_all | -0.36 (-0.52, -0.20), P 1.00 | -0.06 (-0.16, +0.04), P 0.92 | gate met |
| dqfd_e_pretrain − ppo_200k | -0.28 (-0.44, -0.12), P 1.00 | -0.10 (-0.24, +0.02), P 0.96 | gate met |
| dqfd_e_final − random | -0.34 (-0.48, -0.20), P 1.00 | -0.12 (-0.22, -0.04), P 1.00 | **gate NOT met** |
| dqfd_e_final − bc_iron_all | -0.46 (-0.60, -0.32), P 1.00 | -0.14 (-0.24, -0.06), P 1.00 | **gate NOT met** |
| dqfd_e_final − ppo_200k | -0.38 (-0.52, -0.24), P 1.00 | -0.18 (-0.30, -0.08), P 1.00 | **gate NOT met** |
| dqfd_e_final − dqfd_e_pretrain | -0.10 (-0.20, +0.00), P 0.99 | -0.08 (-0.16, -0.02), P 1.00 | gate met |
| dqfd_e_final − dqfd_d_final | -0.24 (-0.36, -0.12), P 1.00 | -0.14 (-0.24, -0.06), P 1.00 | **gate NOT met** |
| dqfd_e_final − dqfd_c_final | -0.16 (-0.28, -0.06), P 1.00 | -0.02 (-0.06, +0.00), P 1.00 | **gate NOT met** |
| dqfd_e_final − dqfd_r1_final | -0.02 (-0.06, +0.00), P 1.00 | +0.00 (+0.00, +0.00), P 1.00 | **gate NOT met** |
| dqfd_e_pretrain − dqfd_c_pretrain | -0.06 (-0.18, +0.06), P 0.86 | -0.02 (-0.12, +0.08), P 0.72 | **gate NOT met** |
| dqfd_e_pretrain − dqfd_d_pretrain | +0.00 (-0.14, +0.14), P 0.56 | -0.02 (-0.14, +0.10), P 0.70 | gate met |

## Training (from each run's training log)

| config | run | pretraining updates | n-step | ε (start→min) | agent buffer | update interval (env steps) | online updates | target syncs (online) | env steps | end | device | batched loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | iron_t1 | 10000 | 3 | 1.0->0.05 | 10000 | 400 | 347 | 0 (every 1000 updates) | 139769 | signal | cuda | False |
| B | iron_b1 | 10000 | 3 | 1.0->0.05 | 10000 | 400 | 2498 | 2 (every 1000 updates) | 1000000 | budget | cuda | False |
| C | iron_c1 | 10000 | 3 | 1.0->0.05 | 10000 | 4 | 249750 | 249 (every 1000 updates) | 1000000 | budget | cpu | True |
| D | iron_d1 | 200000 | 10 | 0.01->0.01 | 100000 | 4 | 249750 | 24 (every 10000 updates) | 1000000 | budget | cpu | True |
| E | iron_e1 | 6000 | 10 | 0.01->0.01 | 100000 | 4 | 249750 | 25 (every 10000 updates) | 1000000 | budget | cpu | True |
| R1 | iron_r1 | 200000 | 10 | 0.01->0.01 | 100000 | 4 | 249750 | 24 (every 10000 updates) | 1000000 | budget | cpu | True |

Configs A and B ran with the update interval at 400 env steps (the agent default) and are reported as run.

Config E is Config D with one change: 6,000 pretraining updates instead of 200,000 (on all 296 demos; pretraining seed 0; training world seeds 600000+n). It is a single-factor test of whether D's online result depends on over-pretraining. It was pre-registered (NOTES_IRON.md, 2026-12-01) after D's and C's evaluations, the D learning curve and the pretraining study (which selected D's recipe at 6,000 updates by held-out balanced accuracy) had been seen, and before R1's evaluation was known. With 6,000 updates no target copy happens during pretraining (the first is at update 10,000, 4,000 online updates in), and its pretraining gate is weak (top-1 near the always-attack share passes). Evaluation ε is 0.05 for every configuration.

## Descriptive (experiment_table.py; not pre-registered comparisons)

| seeds 200–249 (50 episodes) | random | bc_iron_all | ppo_200k | dqfd_e_pretrain | dqfd_e_final | dqfd_d_final | dqfd_c_final | dqfd_r1_final | dqfd_c_pretrain | dqfd_d_pretrain |
|---|---|---|---|---|---|---|---|---|---|---|
| episodes with ≥ 1 iron ore | 18/50 | 24/50 | 20/50 | 6/50 | 1/50 | 13/50 | 9/50 | 2/50 | 9/50 | 6/50 |
| episodes reaching 3 iron ore | 6/50 | 7/50 | 9/50 | 4/50 | 0/50 | 7/50 | 1/50 | 0/50 | 5/50 | 5/50 |
| iron ore per episode that reached find_iron | 1.00 (40 ep.) | 1.10 (40 ep.) | 1.10 (40 ep.) | 0.50 (40 ep.) | 0.02 (41 ep.) | 0.73 (41 ep.) | 0.34 (41 ep.) | 0.05 (41 ep.) | 0.49 (41 ep.) | 0.40 (40 ep.) |
| iron pickaxes crafted | 5/50 | 5/50 | 8/50 | 4/50 | 0/50 | 6/50 | 1/50 | 0/50 | 5/50 | 5/50 |
| deaths before find_iron / during find_iron | 10 / 21 | 10 / 11 | 10 / 9 | 10 / 3 | 9 / 1 | 9 / 4 | 9 / 9 | 9 / 1 | 9 / 5 | 10 / 2 |
| *secondary:* iron ore / 1000 find_iron steps | 0.116 | 0.090 | 0.128 | 0.056 | 0.003 | 0.094 | 0.049 | 0.006 | 0.061 | 0.050 |
| *secondary:* find_iron steps per episode that reached it | 8,593 | 12,171 | 8,567 | 8,972 | 7,978 | 7,798 | 6,900 | 8,003 | 7,981 | 7,977 |

Paired by seed against random (95% interval, P(difference ≤ 0); 20,000 resamples of the 50 seeds):

| run − random | episodes with ≥ 1 ore | ore per episode | *secondary:* ore / 1000 steps |
|---|---|---|---|
| bc_iron_all | +6 (-3, +15), P 0.11 | +0.08 (-0.32, +0.50), P 0.38 | -0.026 (-0.095, +0.034), P 0.81 |
| ppo_200k | +2 (-7, +11), P 0.37 | +0.08 (-0.36, +0.54), P 0.39 | +0.012 (-0.071, +0.102), P 0.40 |
| dqfd_e_pretrain | -12 (-19, -5), P 1.00 | -0.40 (-0.82, +0.02), P 0.97 | -0.061 (-0.127, +0.002), P 0.97 |
| dqfd_e_final | -17 (-24, -10), P 1.00 | -0.78 (-1.10, -0.48), P 1.00 | -0.113 (-0.175, -0.067), P 1.00 |
| dqfd_d_final | -5 (-14, +4), P 0.89 | -0.20 (-0.62, +0.22), P 0.84 | -0.023 (-0.100, +0.048), P 0.74 |
| dqfd_c_final | -9 (-17, -1), P 0.99 | -0.52 (-0.90, -0.16), P 1.00 | -0.067 (-0.140, -0.004), P 0.98 |
| dqfd_r1_final | -16 (-23, -9), P 1.00 | -0.76 (-1.08, -0.46), P 1.00 | -0.110 (-0.171, -0.064), P 1.00 |
| dqfd_c_pretrain | -9 (-18, +0), P 0.98 | -0.40 (-0.82, +0.02), P 0.97 | -0.055 (-0.128, +0.011), P 0.95 |
| dqfd_d_pretrain | -12 (-21, -3), P 1.00 | -0.48 (-0.92, -0.02), P 0.98 | -0.066 (-0.147, +0.009), P 0.96 |
