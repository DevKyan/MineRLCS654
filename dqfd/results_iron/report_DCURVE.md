# find_iron DQfD D learning curve (exploratory trajectory analysis): pre-registered evaluation (seeds 200-249)

## Validity gate (amended before any DQfD evaluation): a seed passes if get_stone, craft_stone and find_iron entry steps are within ±3 of at least one baseline; met if >= 45 of 50 seeds pass and the non-reaching seeds equal the baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240]

- dqfd_dcurve_env250k: **gate met** (50 of 50 seeds pass; failing []; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_dcurve_env500k: **gate NOT met** (48 of 50 seeds pass; failing [240, 249]; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236] ≠ baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_dcurve_env750k: **gate met** (50 of 50 seeds pass; failing []; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_d_pretrain: **gate met** (50 of 50 seeds pass; failing []; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_d_final: **gate NOT met** (49 of 50 seeds pass; failing [240]; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236] ≠ baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])

## Per run (50 episodes)

| run | ≥1 iron ore | ≥3 iron ore | reached find_iron | deaths before / during find_iron |
|---|---|---|---|---|
| random | 18/50 | 6/50 | 40/50 | 10 / 21 |
| bc_iron_all | 24/50 | 7/50 | 40/50 | 10 / 11 |
| ppo_200k | 20/50 | 9/50 | 40/50 | 10 / 9 |
| dqfd_dcurve_env250k | 11/50 | 6/50 | 40/50 | 10 / 9 |
| dqfd_dcurve_env500k | 7/50 | 3/50 | 41/50 | 9 / 1 |
| dqfd_dcurve_env750k | 7/50 | 2/50 | 40/50 | 10 / 1 |
| dqfd_d_pretrain | 6/50 | 5/50 | 40/50 | 10 / 2 |
| dqfd_d_final | 13/50 | 7/50 | 41/50 | 9 / 4 |

Deaths are reported, not compared (DQfD has no hazard guard).

## Paired by seed (difference in share of episodes; 95% bootstrap interval, 20,000 resamples; P(difference ≤ 0))

| comparison | ≥1 iron ore (primary) | ≥3 iron ore | gate |
|---|---|---|---|
| dqfd_dcurve_env250k − random | -0.14 (-0.30, +0.02), P 0.96 | +0.00 (-0.12, +0.12), P 0.57 | gate met |
| dqfd_dcurve_env250k − bc_iron_all | -0.26 (-0.42, -0.10), P 1.00 | -0.02 (-0.14, +0.10), P 0.68 | gate met |
| dqfd_dcurve_env250k − ppo_200k | -0.18 (-0.34, -0.02), P 0.99 | -0.06 (-0.20, +0.08), P 0.84 | gate met |
| dqfd_dcurve_env500k − random | -0.22 (-0.36, -0.08), P 1.00 | -0.06 (-0.18, +0.06), P 0.88 | **gate NOT met** |
| dqfd_dcurve_env500k − bc_iron_all | -0.34 (-0.50, -0.18), P 1.00 | -0.08 (-0.18, +0.02), P 0.95 | **gate NOT met** |
| dqfd_dcurve_env500k − ppo_200k | -0.26 (-0.44, -0.08), P 1.00 | -0.12 (-0.26, +0.02), P 0.97 | **gate NOT met** |
| dqfd_dcurve_env750k − random | -0.22 (-0.38, -0.06), P 1.00 | -0.08 (-0.20, +0.02), P 0.95 | gate met |
| dqfd_dcurve_env750k − bc_iron_all | -0.34 (-0.50, -0.18), P 1.00 | -0.10 (-0.20, +0.00), P 0.99 | gate met |
| dqfd_dcurve_env750k − ppo_200k | -0.26 (-0.44, -0.08), P 1.00 | -0.14 (-0.26, -0.02), P 0.99 | gate met |
| dqfd_dcurve_env250k − dqfd_d_pretrain | +0.10 (-0.02, +0.22), P 0.08 | +0.02 (-0.08, +0.12), P 0.43 | gate met |
| dqfd_dcurve_env250k − dqfd_d_final | -0.04 (-0.20, +0.12), P 0.73 | -0.02 (-0.14, +0.10), P 0.68 | **gate NOT met** |
| dqfd_dcurve_env500k − dqfd_d_pretrain | +0.02 (-0.10, +0.14), P 0.44 | -0.04 (-0.14, +0.06), P 0.85 | **gate NOT met** |
| dqfd_dcurve_env500k − dqfd_d_final | -0.12 (-0.28, +0.04), P 0.95 | -0.08 (-0.18, +0.02), P 0.95 | **gate NOT met** |
| dqfd_dcurve_env750k − dqfd_d_pretrain | +0.02 (-0.08, +0.12), P 0.42 | -0.06 (-0.16, +0.04), P 0.92 | gate met |
| dqfd_dcurve_env750k − dqfd_d_final | -0.12 (-0.26, +0.02), P 0.96 | -0.10 (-0.20, +0.00), P 0.99 | **gate NOT met** |

## Training (from each run's training log)

| config | run | pretraining updates | n-step | ε (start→min) | agent buffer | update interval (env steps) | online updates | target syncs (online) | env steps | end | device | batched loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | iron_t1 | 10000 | 3 | 1.0->0.05 | 10000 | 400 | 347 | 0 (every 1000 updates) | 139769 | signal | cuda | False |
| B | iron_b1 | 10000 | 3 | 1.0->0.05 | 10000 | 400 | 2498 | 2 (every 1000 updates) | 1000000 | budget | cuda | False |
| C | iron_c1 | 10000 | 3 | 1.0->0.05 | 10000 | 4 | 249750 | 249 (every 1000 updates) | 1000000 | budget | cpu | True |
| D | iron_d1 | 200000 | 10 | 0.01->0.01 | 100000 | 4 | 249750 | 24 (every 10000 updates) | 1000000 | budget | cpu | True |
| R1 | iron_r1 | 200000 | 10 | 0.01->0.01 | 100000 | 4 | 0 | 0 (every 10000 updates) | 0 | not ended | - | - |

Configs A and B ran with the update interval at 400 env steps (the agent default) and are reported as run.

## Trajectory (exploratory; all points reported, none selected or dropped)

Config D's weights at 0 (pretrain-only), 250k, 500k, 750k and 1M (final) env steps, evaluated with the same protocol. Pre-registered after D's and C's evaluation results and D's training-return curve had been seen (NOTES_IRON.md).

| point | env steps | ≥1 iron ore | ≥3 iron ore | reached find_iron | gate |
|---|---|---|---|---|---|
| dqfd_d_pretrain | 0 | 6/50 | 5/50 | 40/50 | gate met |
| dqfd_dcurve_env250k | 250,000 | 11/50 | 6/50 | 40/50 | gate met |
| dqfd_dcurve_env500k | 500,000 | 7/50 | 3/50 | 41/50 | gate NOT met |
| dqfd_dcurve_env750k | 750,000 | 7/50 | 2/50 | 40/50 | gate met |
| dqfd_d_final | 1,000,000 | 13/50 | 7/50 | 41/50 | gate NOT met |

## Descriptive (experiment_table.py; not pre-registered comparisons)

| seeds 200–249 (50 episodes) | random | bc_iron_all | ppo_200k | dqfd_dcurve_env250k | dqfd_dcurve_env500k | dqfd_dcurve_env750k | dqfd_d_pretrain | dqfd_d_final |
|---|---|---|---|---|---|---|---|---|
| episodes with ≥ 1 iron ore | 18/50 | 24/50 | 20/50 | 11/50 | 7/50 | 7/50 | 6/50 | 13/50 |
| episodes reaching 3 iron ore | 6/50 | 7/50 | 9/50 | 6/50 | 3/50 | 2/50 | 5/50 | 7/50 |
| iron ore per episode that reached find_iron | 1.00 (40 ep.) | 1.10 (40 ep.) | 1.10 (40 ep.) | 0.65 (40 ep.) | 0.37 (41 ep.) | 0.30 (40 ep.) | 0.40 (40 ep.) | 0.73 (41 ep.) |
| iron pickaxes crafted | 5/50 | 5/50 | 8/50 | 5/50 | 3/50 | 2/50 | 5/50 | 6/50 |
| deaths before find_iron / during find_iron | 10 / 21 | 10 / 11 | 10 / 9 | 10 / 9 | 9 / 1 | 10 / 1 | 10 / 2 | 9 / 4 |
| *secondary:* iron ore / 1000 find_iron steps | 0.116 | 0.090 | 0.128 | 0.068 | 0.047 | 0.037 | 0.050 | 0.094 |
| *secondary:* find_iron steps per episode that reached it | 8,593 | 12,171 | 8,567 | 9,495 | 7,836 | 8,176 | 7,977 | 7,798 |

Paired by seed against random (95% interval, P(difference ≤ 0); 20,000 resamples of the 50 seeds):

| run − random | episodes with ≥ 1 ore | ore per episode | *secondary:* ore / 1000 steps |
|---|---|---|---|
| bc_iron_all | +6 (-3, +15), P 0.11 | +0.08 (-0.32, +0.50), P 0.38 | -0.026 (-0.095, +0.034), P 0.81 |
| ppo_200k | +2 (-7, +11), P 0.37 | +0.08 (-0.36, +0.54), P 0.39 | +0.012 (-0.071, +0.102), P 0.40 |
| dqfd_dcurve_env250k | -7 (-15, +1), P 0.96 | -0.28 (-0.66, +0.12), P 0.92 | -0.048 (-0.115, +0.016), P 0.93 |
| dqfd_dcurve_env500k | -11 (-18, -4), P 1.00 | -0.50 (-0.84, -0.16), P 1.00 | -0.070 (-0.133, -0.013), P 0.99 |
| dqfd_dcurve_env750k | -11 (-19, -2), P 1.00 | -0.56 (-0.92, -0.22), P 1.00 | -0.080 (-0.144, -0.027), P 1.00 |
| dqfd_d_pretrain | -12 (-21, -3), P 1.00 | -0.48 (-0.92, -0.02), P 0.98 | -0.066 (-0.147, +0.009), P 0.96 |
| dqfd_d_final | -5 (-14, +4), P 0.89 | -0.20 (-0.62, +0.22), P 0.84 | -0.023 (-0.100, +0.048), P 0.74 |
