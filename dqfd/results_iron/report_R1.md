# find_iron DQfD R1 (replicate of Config D, pretraining seed 1): pre-registered evaluation (seeds 200-249)

## Validity gate (amended before any DQfD evaluation): a seed passes if get_stone, craft_stone and find_iron entry steps are within ±3 of at least one baseline; met if >= 45 of 50 seeds pass and the non-reaching seeds equal the baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240]

- dqfd_r1_pretrain: **gate NOT met** (49 of 50 seeds pass; failing [240]; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236] ≠ baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_r1_final: **gate NOT met** (49 of 50 seeds pass; failing [240]; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236] ≠ baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_b_final: **gate met** (50 of 50 seeds pass; failing []; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_c_final: **gate NOT met** (49 of 50 seeds pass; failing [240]; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236] ≠ baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_d_final: **gate NOT met** (49 of 50 seeds pass; failing [240]; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236] ≠ baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_d_pretrain: **gate met** (50 of 50 seeds pass; failing []; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])

## Per run (50 episodes)

| run | ≥1 iron ore | ≥3 iron ore | reached find_iron | deaths before / during find_iron |
|---|---|---|---|---|
| random | 18/50 | 6/50 | 40/50 | 10 / 21 |
| bc_iron_all | 24/50 | 7/50 | 40/50 | 10 / 11 |
| ppo_200k | 20/50 | 9/50 | 40/50 | 10 / 9 |
| dqfd_r1_pretrain | 4/50 | 0/50 | 41/50 | 9 / 2 |
| dqfd_r1_final | 2/50 | 0/50 | 41/50 | 9 / 1 |
| dqfd_b_final | 4/50 | 0/50 | 40/50 | 10 / 7 |
| dqfd_c_final | 9/50 | 1/50 | 41/50 | 9 / 9 |
| dqfd_d_final | 13/50 | 7/50 | 41/50 | 9 / 4 |
| dqfd_d_pretrain | 6/50 | 5/50 | 40/50 | 10 / 2 |

Deaths are reported, not compared (DQfD has no hazard guard).

## Paired by seed (difference in share of episodes; 95% bootstrap interval, 20,000 resamples; P(difference ≤ 0))

| comparison | ≥1 iron ore (primary) | ≥3 iron ore | gate |
|---|---|---|---|
| dqfd_r1_pretrain − random | -0.28 (-0.42, -0.14), P 1.00 | -0.12 (-0.22, -0.04), P 1.00 | **gate NOT met** |
| dqfd_r1_pretrain − bc_iron_all | -0.40 (-0.56, -0.24), P 1.00 | -0.14 (-0.24, -0.06), P 1.00 | **gate NOT met** |
| dqfd_r1_pretrain − ppo_200k | -0.32 (-0.48, -0.16), P 1.00 | -0.18 (-0.30, -0.08), P 1.00 | **gate NOT met** |
| dqfd_r1_final − random | -0.32 (-0.46, -0.18), P 1.00 | -0.12 (-0.22, -0.04), P 1.00 | **gate NOT met** |
| dqfd_r1_final − bc_iron_all | -0.44 (-0.58, -0.30), P 1.00 | -0.14 (-0.24, -0.06), P 1.00 | **gate NOT met** |
| dqfd_r1_final − ppo_200k | -0.36 (-0.52, -0.20), P 1.00 | -0.18 (-0.30, -0.08), P 1.00 | **gate NOT met** |
| dqfd_r1_final − dqfd_r1_pretrain | -0.04 (-0.12, +0.04), P 0.91 | +0.00 (+0.00, +0.00), P 1.00 | gate met |
| dqfd_r1_final − dqfd_b_final | -0.04 (-0.14, +0.06), P 0.85 | +0.00 (+0.00, +0.00), P 1.00 | **gate NOT met** |
| dqfd_r1_final − dqfd_c_final | -0.14 (-0.26, -0.02), P 0.99 | -0.02 (-0.06, +0.00), P 1.00 | **gate NOT met** |
| dqfd_r1_final − dqfd_d_final | -0.22 (-0.34, -0.12), P 1.00 | -0.14 (-0.24, -0.06), P 1.00 | **gate NOT met** |
| dqfd_r1_pretrain − dqfd_d_pretrain | -0.04 (-0.16, +0.08), P 0.79 | -0.10 (-0.20, -0.02), P 1.00 | **gate NOT met** |
| dqfd_r1_final − dqfd_final | not available (its CSVs do not exist yet) | | |

## Training (from each run's training log)

| config | run | pretraining updates | n-step | ε (start→min) | agent buffer | update interval (env steps) | online updates | target syncs (online) | env steps | end | device | batched loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | iron_t1 | 10000 | 3 | 1.0->0.05 | 10000 | 400 | 347 | 0 (every 1000 updates) | 139769 | signal | cuda | False |
| B | iron_b1 | 10000 | 3 | 1.0->0.05 | 10000 | 400 | 2498 | 2 (every 1000 updates) | 1000000 | budget | cuda | False |
| C | iron_c1 | 10000 | 3 | 1.0->0.05 | 10000 | 4 | 249750 | 249 (every 1000 updates) | 1000000 | budget | cpu | True |
| D | iron_d1 | 200000 | 10 | 0.01->0.01 | 100000 | 4 | 249750 | 24 (every 10000 updates) | 1000000 | budget | cpu | True |
| R1 | iron_r1 | 200000 | 10 | 0.01->0.01 | 100000 | 4 | 249750 | 24 (every 10000 updates) | 1000000 | budget | cpu | True |

Configs A and B ran with the update interval at 400 env steps (the agent default) and are reported as run.

Config D was designed after A, B and C had run (sequential design; see NOTES_IRON.md). It changes six settings at once (pretraining length, target sync, n-step, exploration ε, priority ε and agent buffer size), so a difference from C is not attributable to any one of them. Evaluation ε is 0.05 for every configuration.

R1 is a replicate of Config D (every setting identical except the pretraining seed, 1 instead of 0, and the training world seeds, 500000+n instead of 400000+n), run to estimate run-to-run variation. It is not a new configuration. It was pre-registered after D's and C's evaluation results had been seen (NOTES_IRON.md).

## Descriptive (experiment_table.py; not pre-registered comparisons)

| seeds 200–249 (50 episodes) | random | bc_iron_all | ppo_200k | dqfd_r1_pretrain | dqfd_r1_final | dqfd_b_final | dqfd_c_final | dqfd_d_final | dqfd_d_pretrain |
|---|---|---|---|---|---|---|---|---|---|
| episodes with ≥ 1 iron ore | 18/50 | 24/50 | 20/50 | 4/50 | 2/50 | 4/50 | 9/50 | 13/50 | 6/50 |
| episodes reaching 3 iron ore | 6/50 | 7/50 | 9/50 | 0/50 | 0/50 | 0/50 | 1/50 | 7/50 | 5/50 |
| iron ore per episode that reached find_iron | 1.00 (40 ep.) | 1.10 (40 ep.) | 1.10 (40 ep.) | 0.15 (41 ep.) | 0.05 (41 ep.) | 0.15 (40 ep.) | 0.34 (41 ep.) | 0.73 (41 ep.) | 0.40 (40 ep.) |
| iron pickaxes crafted | 5/50 | 5/50 | 8/50 | 0/50 | 0/50 | 0/50 | 1/50 | 6/50 | 5/50 |
| deaths before find_iron / during find_iron | 10 / 21 | 10 / 11 | 10 / 9 | 9 / 2 | 9 / 1 | 10 / 7 | 9 / 9 | 9 / 4 | 10 / 2 |
| *secondary:* iron ore / 1000 find_iron steps | 0.116 | 0.090 | 0.128 | 0.018 | 0.006 | 0.017 | 0.049 | 0.094 | 0.050 |
| *secondary:* find_iron steps per episode that reached it | 8,593 | 12,171 | 8,567 | 8,057 | 8,003 | 8,597 | 6,900 | 7,798 | 7,977 |

Paired by seed against random (95% interval, P(difference ≤ 0); 20,000 resamples of the 50 seeds):

| run − random | episodes with ≥ 1 ore | ore per episode | *secondary:* ore / 1000 steps |
|---|---|---|---|
| bc_iron_all | +6 (-3, +15), P 0.11 | +0.08 (-0.32, +0.50), P 0.38 | -0.026 (-0.095, +0.034), P 0.81 |
| ppo_200k | +2 (-7, +11), P 0.37 | +0.08 (-0.36, +0.54), P 0.39 | +0.012 (-0.071, +0.102), P 0.40 |
| dqfd_r1_pretrain | -14 (-22, -7), P 1.00 | -0.68 (-1.02, -0.36), P 1.00 | -0.098 (-0.161, -0.049), P 1.00 |
| dqfd_r1_final | -16 (-23, -9), P 1.00 | -0.76 (-1.08, -0.46), P 1.00 | -0.110 (-0.171, -0.064), P 1.00 |
| dqfd_b_final | -14 (-22, -6), P 1.00 | -0.68 (-1.02, -0.34), P 1.00 | -0.099 (-0.164, -0.047), P 1.00 |
| dqfd_c_final | -9 (-17, -1), P 0.99 | -0.52 (-0.90, -0.16), P 1.00 | -0.067 (-0.140, -0.004), P 0.98 |
| dqfd_d_final | -5 (-14, +4), P 0.89 | -0.20 (-0.62, +0.22), P 0.84 | -0.023 (-0.100, +0.048), P 0.74 |
| dqfd_d_pretrain | -12 (-21, -3), P 1.00 | -0.48 (-0.92, -0.02), P 0.98 | -0.066 (-0.147, +0.009), P 0.96 |
