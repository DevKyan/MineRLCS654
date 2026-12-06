# find_iron DQfD Config B: pre-registered evaluation (seeds 200-249)

## Validity gate (amended before any DQfD evaluation): a seed passes if get_stone, craft_stone and find_iron entry steps are within ±3 of at least one baseline; met if >= 45 of 50 seeds pass and the non-reaching seeds equal the baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240]

- dqfd_b_pretrain: **gate NOT met** (49 of 50 seeds pass; failing [240]; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236] ≠ baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_b_final: **gate met** (50 of 50 seeds pass; failing []; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])

## Per run (50 episodes)

| run | ≥1 iron ore | ≥3 iron ore | reached find_iron | deaths before / during find_iron |
|---|---|---|---|---|
| random | 18/50 | 6/50 | 40/50 | 10 / 21 |
| bc_iron_all | 24/50 | 7/50 | 40/50 | 10 / 11 |
| ppo_200k | 20/50 | 9/50 | 40/50 | 10 / 9 |
| dqfd_b_pretrain | 16/50 | 4/50 | 41/50 | 9 / 10 |
| dqfd_b_final | 4/50 | 0/50 | 40/50 | 10 / 7 |

Deaths are reported, not compared (DQfD has no hazard guard).

## Paired by seed (difference in share of episodes; 95% bootstrap interval, 20,000 resamples; P(difference ≤ 0))

| comparison | ≥1 iron ore (primary) | ≥3 iron ore | gate |
|---|---|---|---|
| dqfd_b_pretrain − random | -0.04 (-0.22, +0.14), P 0.70 | -0.04 (-0.16, +0.08), P 0.79 | **gate NOT met** |
| dqfd_b_pretrain − bc_iron_all | -0.16 (-0.32, +0.00), P 0.97 | -0.06 (-0.18, +0.06), P 0.88 | **gate NOT met** |
| dqfd_b_pretrain − ppo_200k | -0.08 (-0.26, +0.10), P 0.85 | -0.10 (-0.22, +0.02), P 0.96 | **gate NOT met** |
| dqfd_b_final − random | -0.28 (-0.44, -0.12), P 1.00 | -0.12 (-0.22, -0.04), P 1.00 | gate met |
| dqfd_b_final − bc_iron_all | -0.40 (-0.54, -0.26), P 1.00 | -0.14 (-0.24, -0.06), P 1.00 | gate met |
| dqfd_b_final − ppo_200k | -0.32 (-0.50, -0.14), P 1.00 | -0.18 (-0.30, -0.08), P 1.00 | gate met |
| dqfd_b_final − dqfd_b_pretrain | -0.24 (-0.38, -0.10), P 1.00 | -0.08 (-0.16, -0.02), P 1.00 | gate met |

## Descriptive (experiment_table.py; not pre-registered comparisons)

| seeds 200–249 (50 episodes) | random | bc_iron_all | ppo_200k | dqfd_b_pretrain | dqfd_b_final |
|---|---|---|---|---|---|
| episodes with ≥ 1 iron ore | 18/50 | 24/50 | 20/50 | 16/50 | 4/50 |
| episodes reaching 3 iron ore | 6/50 | 7/50 | 9/50 | 4/50 | 0/50 |
| iron ore per episode that reached find_iron | 1.00 (40 ep.) | 1.10 (40 ep.) | 1.10 (40 ep.) | 0.73 (41 ep.) | 0.15 (40 ep.) |
| iron pickaxes crafted | 5/50 | 5/50 | 8/50 | 4/50 | 0/50 |
| deaths before find_iron / during find_iron | 10 / 21 | 10 / 11 | 10 / 9 | 9 / 10 | 10 / 7 |
| *secondary:* iron ore / 1000 find_iron steps | 0.116 | 0.090 | 0.128 | 0.069 | 0.017 |
| *secondary:* find_iron steps per episode that reached it | 8,593 | 12,171 | 8,567 | 10,626 | 8,597 |

Paired by seed against random (95% interval, P(difference ≤ 0); 20,000 resamples of the 50 seeds):

| run − random | episodes with ≥ 1 ore | ore per episode | *secondary:* ore / 1000 steps |
|---|---|---|---|
| bc_iron_all | +6 (-3, +15), P 0.11 | +0.08 (-0.32, +0.50), P 0.38 | -0.026 (-0.095, +0.034), P 0.81 |
| ppo_200k | +2 (-7, +11), P 0.37 | +0.08 (-0.36, +0.54), P 0.39 | +0.012 (-0.071, +0.102), P 0.40 |
| dqfd_b_pretrain | -2 (-11, +7), P 0.71 | -0.20 (-0.62, +0.20), P 0.84 | -0.048 (-0.117, +0.013), P 0.94 |
| dqfd_b_final | -14 (-22, -6), P 1.00 | -0.68 (-1.02, -0.34), P 1.00 | -0.099 (-0.164, -0.047), P 1.00 |
