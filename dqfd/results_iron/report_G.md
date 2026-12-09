# find_iron DQfD Config G (exploratory: 12k pretraining, 7 baseline actions, N=200 demos, parity interface): pre-registered evaluation (seeds 200-249)

## Validity gate (amended before any DQfD evaluation): a seed passes if get_stone, craft_stone and find_iron entry steps are within ±3 of at least one baseline; met if >= 45 of 50 seeds pass and the non-reaching seeds equal the baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240]

- dqfd_g_pretrain: **gate met** (50 of 50 seeds pass; failing []; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_g_final: **gate NOT met** (49 of 50 seeds pass; failing [240]; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236] ≠ baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_f_final: **gate met** (50 of 50 seeds pass; failing []; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_e_final: **gate NOT met** (49 of 50 seeds pass; failing [240]; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236] ≠ baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_d_final: **gate NOT met** (49 of 50 seeds pass; failing [240]; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236] ≠ baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_f_pretrain: **gate NOT met** (49 of 50 seeds pass; failing [240]; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236] ≠ baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_e_pretrain: **gate met** (50 of 50 seeds pass; failing []; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_d_pretrain: **gate met** (50 of 50 seeds pass; failing []; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])

## Per run (50 episodes)

| run | ≥1 iron ore | ≥3 iron ore | reached find_iron | deaths before / during find_iron |
|---|---|---|---|---|
| random | 18/50 | 6/50 | 40/50 | 10 / 21 |
| bc_iron_all | 24/50 | 7/50 | 40/50 | 10 / 11 |
| ppo_200k | 20/50 | 9/50 | 40/50 | 10 / 9 |
| dqfd_g_pretrain | 19/50 | 11/50 | 40/50 | 10 / 13 |
| dqfd_g_final | 8/50 | 3/50 | 41/50 | 9 / 4 |
| dqfd_f_final | 11/50 | 4/50 | 40/50 | 10 / 4 |
| dqfd_e_final | 1/50 | 0/50 | 41/50 | 9 / 1 |
| dqfd_d_final | 13/50 | 7/50 | 41/50 | 9 / 4 |
| dqfd_f_pretrain | 11/50 | 5/50 | 41/50 | 9 / 4 |
| dqfd_e_pretrain | 6/50 | 4/50 | 40/50 | 10 / 3 |
| dqfd_d_pretrain | 6/50 | 5/50 | 40/50 | 10 / 2 |

Deaths are reported, not compared (G's and F's arms play with a hazard guard; D's and E's arms without).

## Paired by seed (difference in share of episodes; 95% bootstrap interval, 20,000 resamples; P(difference ≤ 0))

| comparison | ≥1 iron ore (primary) | ≥3 iron ore | gate |
|---|---|---|---|
| dqfd_g_pretrain − random | +0.02 (-0.14, +0.20), P 0.46 | +0.10 (-0.04, +0.26), P 0.12 | gate met |
| dqfd_g_pretrain − bc_iron_all | -0.10 (-0.26, +0.06), P 0.90 | +0.08 (-0.06, +0.22), P 0.17 | gate met |
| dqfd_g_pretrain − ppo_200k | -0.02 (-0.18, +0.14), P 0.64 | +0.04 (-0.12, +0.20), P 0.35 | gate met |
| dqfd_g_final − random | -0.20 (-0.36, -0.04), P 1.00 | -0.06 (-0.16, +0.04), P 0.91 | **gate NOT met** |
| dqfd_g_final − bc_iron_all | -0.32 (-0.48, -0.14), P 1.00 | -0.08 (-0.20, +0.04), P 0.93 | **gate NOT met** |
| dqfd_g_final − ppo_200k | -0.24 (-0.42, -0.06), P 1.00 | -0.12 (-0.26, +0.02), P 0.97 | **gate NOT met** |
| dqfd_g_final − dqfd_g_pretrain | -0.22 (-0.36, -0.08), P 1.00 | -0.16 (-0.28, -0.04), P 1.00 | gate met |
| dqfd_g_final − dqfd_f_final | -0.06 (-0.22, +0.10), P 0.80 | -0.02 (-0.10, +0.06), P 0.75 | **gate NOT met** |
| dqfd_g_final − dqfd_e_final | +0.14 (+0.06, +0.24), P 0.00 | +0.06 (+0.00, +0.14), P 0.05 | **gate NOT met** |
| dqfd_g_final − dqfd_d_final | -0.10 (-0.24, +0.04), P 0.93 | -0.08 (-0.18, +0.02), P 0.95 | **gate NOT met** |
| dqfd_g_pretrain − dqfd_f_pretrain | +0.16 (-0.02, +0.32), P 0.04 | +0.12 (-0.02, +0.26), P 0.06 | **gate NOT met** |
| dqfd_g_pretrain − dqfd_e_pretrain | +0.26 (+0.10, +0.42), P 0.00 | +0.14 (+0.00, +0.28), P 0.04 | gate met |
| dqfd_g_pretrain − dqfd_d_pretrain | +0.26 (+0.10, +0.42), P 0.00 | +0.12 (-0.02, +0.26), P 0.05 | gate met |

## Training (from each run's training log)

| config | run | pretraining updates | n-step | ε (start→min) | agent buffer | update interval (env steps) | online updates | target syncs (online) | env steps | end | device | batched loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | iron_t1 | 10000 | 3 | 1.0->0.05 | 10000 | 400 | 347 | 0 (every 1000 updates) | 139769 | signal | cuda | False |
| B | iron_b1 | 10000 | 3 | 1.0->0.05 | 10000 | 400 | 2498 | 2 (every 1000 updates) | 1000000 | budget | cuda | False |
| C | iron_c1 | 10000 | 3 | 1.0->0.05 | 10000 | 4 | 249750 | 249 (every 1000 updates) | 1000000 | budget | cpu | True |
| D | iron_d1 | 200000 | 10 | 0.01->0.01 | 100000 | 4 | 249750 | 24 (every 10000 updates) | 1000000 | budget | cpu | True |
| E | iron_e1 | 6000 | 10 | 0.01->0.01 | 100000 | 4 | 249750 | 25 (every 10000 updates) | 1000000 | budget | cpu | True |
| F | iron_f1 | 6000 | 10 | 0.01->0.01 | 100000 | 4 | 249750 | 25 (every 10000 updates) | 1000000 | budget | cpu | True |
| G | iron_g1 | 12000 | 10 | 0.01->0.01 | 100000 | 4 | 249750 | 25 (every 10000 updates) | 1000000 | budget | cpu | True |
| R1 | iron_r1 | 200000 | 10 | 0.01->0.01 | 100000 | 4 | 249750 | 24 (every 10000 updates) | 1000000 | budget | cpu | True |

Configs A and B ran with the update interval at 400 env steps (the agent default) and are reported as run.

## Config G: primary (pre-registered 2026-12-03; exploratory)

≥ 1 iron ore, paired by seed, 95% bootstrap interval (20,000 resamples, RNG seed 0). "Improved" only if the lower bound is above 0.

- dqfd_g_final − dqfd_f_final: **not improved (-0.06, interval -0.22 to +0.10; gate NOT met)**
- dqfd_g_final − dqfd_e_final: **improved (+0.14, interval +0.06 to +0.24; gate NOT met)**

Run iron_g1: action set h7 (H7_V1, 7 actions), expert index iron/cache/windows_N200_h7.npz (N=200), expert buffer 66882 of capacity 80000.

Config G changes several factors at once against D, E and F (pretraining length 12,000 updates, the 7-action set the baselines use with the BC baseline's demo labels, N=200 expert windows, F's parity interface; training world seeds 800000+n), so no single cause can be assigned to any difference. One run, no tuning, no replicate. It was pre-registered (NOTES_IRON.md, 2026-12-03) after the evaluations of A-E, the final 210-episode DQfD run (entry G of the v3 final 210 runs is a different thing: D final had 17/210 episodes with ≥ 1 iron ore there, against 61/210 for entry G; context only, not recomputed here) and before any F or G result existed. Evaluation ε is 0.05.

## Interface counters (descriptive; not compared)

Policy steps, forced-attack overrides, steps above the attack-up limit, steps with a hazard in view, forward steps blocked by the hazard guard, and steps whose executed action differed from the chosen one.

| source | episodes | steps | forced_attack | up_limit | hazard_in_view | hazard_blocked | replaced |
|---|---|---|---|---|---|---|---|
| eval dqfd_g_pretrain | 50 | 386916 | 70215 | 100282 | 1287 | 735 | 70394 |
| eval dqfd_g_final | 50 | 360588 | 13980 | 303748 | 652 | 49 | 14029 |
| training (iron_g1) | | 997011 | 229289 | 205007 | 3264 | 341 | 229289 |

## Descriptive (experiment_table.py; not pre-registered comparisons)

| seeds 200–249 (50 episodes) | random | bc_iron_all | ppo_200k | dqfd_g_pretrain | dqfd_g_final | dqfd_f_final | dqfd_e_final | dqfd_d_final | dqfd_f_pretrain | dqfd_e_pretrain | dqfd_d_pretrain |
|---|---|---|---|---|---|---|---|---|---|---|---|
| episodes with ≥ 1 iron ore | 18/50 | 24/50 | 20/50 | 19/50 | 8/50 | 11/50 | 1/50 | 13/50 | 11/50 | 6/50 | 6/50 |
| episodes reaching 3 iron ore | 6/50 | 7/50 | 9/50 | 11/50 | 3/50 | 4/50 | 0/50 | 7/50 | 5/50 | 4/50 | 5/50 |
| iron ore per episode that reached find_iron | 1.00 (40 ep.) | 1.10 (40 ep.) | 1.10 (40 ep.) | 1.20 (40 ep.) | 0.39 (41 ep.) | 0.55 (40 ep.) | 0.02 (41 ep.) | 0.73 (41 ep.) | 0.61 (41 ep.) | 0.50 (40 ep.) | 0.40 (40 ep.) |
| iron pickaxes crafted | 5/50 | 5/50 | 8/50 | 8/50 | 2/50 | 3/50 | 0/50 | 6/50 | 5/50 | 4/50 | 5/50 |
| deaths before find_iron / during find_iron | 10 / 21 | 10 / 11 | 10 / 9 | 10 / 13 | 9 / 4 | 10 / 4 | 9 / 1 | 9 / 4 | 9 / 4 | 10 / 3 | 10 / 2 |
| *secondary:* iron ore / 1000 find_iron steps | 0.116 | 0.090 | 0.128 | 0.123 | 0.044 | 0.053 | 0.003 | 0.094 | 0.061 | 0.056 | 0.050 |
| *secondary:* find_iron steps per episode that reached it | 8,593 | 12,171 | 8,567 | 9,732 | 8,828 | 10,287 | 7,978 | 7,798 | 9,982 | 8,972 | 7,977 |

Paired by seed against random (95% interval, P(difference ≤ 0); 20,000 resamples of the 50 seeds):

| run − random | episodes with ≥ 1 ore | ore per episode | *secondary:* ore / 1000 steps |
|---|---|---|---|
| bc_iron_all | +6 (-3, +15), P 0.11 | +0.08 (-0.32, +0.50), P 0.38 | -0.026 (-0.095, +0.034), P 0.81 |
| ppo_200k | +2 (-7, +11), P 0.37 | +0.08 (-0.36, +0.54), P 0.39 | +0.012 (-0.071, +0.102), P 0.40 |
| dqfd_g_pretrain | +1 (-8, +9), P 0.46 | +0.16 (-0.30, +0.64), P 0.27 | +0.007 (-0.075, +0.094), P 0.44 |
| dqfd_g_final | -10 (-18, -2), P 1.00 | -0.48 (-0.82, -0.14), P 1.00 | -0.072 (-0.133, -0.020), P 1.00 |
| dqfd_f_final | -7 (-16, +2), P 0.94 | -0.36 (-0.78, +0.06), P 0.96 | -0.063 (-0.132, -0.001), P 0.98 |
| dqfd_e_final | -17 (-24, -10), P 1.00 | -0.78 (-1.10, -0.48), P 1.00 | -0.113 (-0.175, -0.067), P 1.00 |
| dqfd_d_final | -5 (-14, +4), P 0.89 | -0.20 (-0.62, +0.22), P 0.84 | -0.023 (-0.100, +0.048), P 0.74 |
| dqfd_f_pretrain | -7 (-16, +2), P 0.94 | -0.30 (-0.72, +0.14), P 0.92 | -0.055 (-0.123, +0.005), P 0.97 |
| dqfd_e_pretrain | -12 (-19, -5), P 1.00 | -0.40 (-0.82, +0.02), P 0.97 | -0.061 (-0.127, +0.002), P 0.97 |
| dqfd_d_pretrain | -12 (-21, -3), P 1.00 | -0.48 (-0.92, -0.02), P 0.98 | -0.066 (-0.147, +0.009), P 0.96 |
