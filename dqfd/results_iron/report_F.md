# find_iron DQfD Config F (Config E with the baselines' interface): pre-registered evaluation (seeds 200-249)

## Validity gate (amended before any DQfD evaluation): a seed passes if get_stone, craft_stone and find_iron entry steps are within ±3 of at least one baseline; met if >= 45 of 50 seeds pass and the non-reaching seeds equal the baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240]

- dqfd_f_pretrain: **gate NOT met** (49 of 50 seeds pass; failing [240]; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236] ≠ baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_f_final: **gate met** (50 of 50 seeds pass; failing []; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_dparity_final: **gate met** (50 of 50 seeds pass; failing []; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_e_final: **gate NOT met** (49 of 50 seeds pass; failing [240]; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236] ≠ baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_e_pretrain: **gate met** (50 of 50 seeds pass; failing []; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])
- dqfd_d_final: **gate NOT met** (49 of 50 seeds pass; failing [240]; non-reaching [202, 204, 213, 215, 216, 217, 222, 232, 236] ≠ baselines' [202, 204, 213, 215, 216, 217, 222, 232, 236, 240])

## Per run (50 episodes)

| run | ≥1 iron ore | ≥3 iron ore | reached find_iron | deaths before / during find_iron |
|---|---|---|---|---|
| random | 18/50 | 6/50 | 40/50 | 10 / 21 |
| bc_iron_all | 24/50 | 7/50 | 40/50 | 10 / 11 |
| ppo_200k | 20/50 | 9/50 | 40/50 | 10 / 9 |
| dqfd_f_pretrain | 11/50 | 5/50 | 41/50 | 9 / 4 |
| dqfd_f_final | 11/50 | 4/50 | 40/50 | 10 / 4 |
| dqfd_dparity_final | 8/50 | 2/50 | 40/50 | 10 / 3 |
| dqfd_e_final | 1/50 | 0/50 | 41/50 | 9 / 1 |
| dqfd_e_pretrain | 6/50 | 4/50 | 40/50 | 10 / 3 |
| dqfd_d_final | 13/50 | 7/50 | 41/50 | 9 / 4 |

Deaths are reported, not compared (F's arms play with a hazard guard; the other DQfD arms without).

## Paired by seed (difference in share of episodes; 95% bootstrap interval, 20,000 resamples; P(difference ≤ 0))

| comparison | ≥1 iron ore (primary) | ≥3 iron ore | gate |
|---|---|---|---|
| dqfd_f_pretrain − random | -0.14 (-0.32, +0.04), P 0.95 | -0.02 (-0.14, +0.10), P 0.69 | **gate NOT met** |
| dqfd_f_pretrain − bc_iron_all | -0.26 (-0.42, -0.10), P 1.00 | -0.04 (-0.16, +0.06), P 0.82 | **gate NOT met** |
| dqfd_f_pretrain − ppo_200k | -0.18 (-0.36, +0.00), P 0.98 | -0.08 (-0.22, +0.06), P 0.89 | **gate NOT met** |
| dqfd_f_final − random | -0.14 (-0.32, +0.04), P 0.95 | -0.04 (-0.16, +0.06), P 0.82 | gate met |
| dqfd_f_final − bc_iron_all | -0.26 (-0.42, -0.10), P 1.00 | -0.06 (-0.20, +0.06), P 0.86 | gate met |
| dqfd_f_final − ppo_200k | -0.18 (-0.36, +0.00), P 0.98 | -0.10 (-0.24, +0.04), P 0.94 | gate met |
| dqfd_dparity_final − random | -0.20 (-0.36, -0.04), P 1.00 | -0.08 (-0.20, +0.02), P 0.95 | gate met |
| dqfd_dparity_final − bc_iron_all | -0.32 (-0.46, -0.18), P 1.00 | -0.10 (-0.20, -0.02), P 1.00 | gate met |
| dqfd_dparity_final − ppo_200k | -0.24 (-0.42, -0.06), P 1.00 | -0.14 (-0.26, -0.02), P 0.99 | gate met |
| dqfd_f_final − dqfd_f_pretrain | +0.00 (-0.14, +0.14), P 0.56 | -0.02 (-0.14, +0.10), P 0.69 | gate met |
| dqfd_f_final − dqfd_e_final | +0.20 (+0.08, +0.32), P 0.00 | +0.08 (+0.02, +0.16), P 0.02 | **gate NOT met** |
| dqfd_f_pretrain − dqfd_e_pretrain | +0.10 (-0.02, +0.22), P 0.08 | +0.02 (-0.06, +0.10), P 0.41 | **gate NOT met** |
| dqfd_dparity_final − dqfd_d_final | -0.10 (-0.26, +0.04), P 0.92 | -0.10 (-0.22, +0.00), P 0.97 | **gate NOT met** |
| dqfd_f_final − dqfd_d_final | -0.04 (-0.20, +0.12), P 0.72 | -0.06 (-0.18, +0.06), P 0.86 | **gate NOT met** |

## Training (from each run's training log)

| config | run | pretraining updates | n-step | ε (start→min) | agent buffer | update interval (env steps) | online updates | target syncs (online) | env steps | end | device | batched loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | iron_t1 | 10000 | 3 | 1.0->0.05 | 10000 | 400 | 347 | 0 (every 1000 updates) | 139769 | signal | cuda | False |
| B | iron_b1 | 10000 | 3 | 1.0->0.05 | 10000 | 400 | 2498 | 2 (every 1000 updates) | 1000000 | budget | cuda | False |
| C | iron_c1 | 10000 | 3 | 1.0->0.05 | 10000 | 4 | 249750 | 249 (every 1000 updates) | 1000000 | budget | cpu | True |
| D | iron_d1 | 200000 | 10 | 0.01->0.01 | 100000 | 4 | 249750 | 24 (every 10000 updates) | 1000000 | budget | cpu | True |
| E | iron_e1 | 6000 | 10 | 0.01->0.01 | 100000 | 4 | 249750 | 25 (every 10000 updates) | 1000000 | budget | cpu | True |
| F | iron_f1 | 6000 | 10 | 0.01->0.01 | 100000 | 4 | 249750 | 25 (every 10000 updates) | 1000000 | budget | cpu | True |
| G | iron_g1 | 12000 | 10 | 0.01->0.01 | 100000 | 4 | 0 | 0 (every 10000 updates) | 0 | not ended | - | - |
| R1 | iron_r1 | 200000 | 10 | 0.01->0.01 | 100000 | 4 | 249750 | 24 (every 10000 updates) | 1000000 | budget | cpu | True |

Configs A and B ran with the update interval at 400 env steps (the agent default) and are reported as run.

Config F is Config E with one change, the policy interface, online and in evaluation: attack held on every step, released while looking more than 45° up (ATTACK_UP_LIMIT), and a hazard guard that turns a forward step into a 5° right turn while water or lava is in the centre of the view (the macro agent's detector). The wrapper is iron/interface.py's ParityShaping in both places; the demos and E's pretraining recipe are unchanged (training world seeds 700000+n). Primary: F final − E final on ≥ 1 iron ore. dqfd_dparity_final is Config D's final weights (no new training) evaluated with F's interface. It was pre-registered (NOTES_IRON.md, 2026-12-02) after the evaluations of D, R1 and E had been seen. Evaluation ε is 0.05.

## Interface counters (descriptive; not compared)

Policy steps, forced-attack overrides, steps above the attack-up limit, steps with a hazard in view, forward steps blocked by the hazard guard, and steps whose executed action differed from the chosen one.

| source | episodes | steps | forced_attack | up_limit | hazard_in_view | hazard_blocked | replaced |
|---|---|---|---|---|---|---|---|
| eval dqfd_f_pretrain | 50 | 407602 | 87943 | 54554 | 577 | 19 | 87948 |
| eval dqfd_f_final | 50 | 409797 | 80135 | 233143 | 421 | 96 | 80153 |
| eval dqfd_dparity_final | 50 | 409863 | 33838 | 297251 | 149 | 45 | 33851 |
| training (iron_f1) | | 999424 | 265664 | 275655 | 549 | 25 | 265677 |

## Descriptive (experiment_table.py; not pre-registered comparisons)

| seeds 200–249 (50 episodes) | random | bc_iron_all | ppo_200k | dqfd_f_pretrain | dqfd_f_final | dqfd_dparity_final | dqfd_e_final | dqfd_e_pretrain | dqfd_d_final |
|---|---|---|---|---|---|---|---|---|---|
| episodes with ≥ 1 iron ore | 18/50 | 24/50 | 20/50 | 11/50 | 11/50 | 8/50 | 1/50 | 6/50 | 13/50 |
| episodes reaching 3 iron ore | 6/50 | 7/50 | 9/50 | 5/50 | 4/50 | 2/50 | 0/50 | 4/50 | 7/50 |
| iron ore per episode that reached find_iron | 1.00 (40 ep.) | 1.10 (40 ep.) | 1.10 (40 ep.) | 0.61 (41 ep.) | 0.55 (40 ep.) | 0.42 (40 ep.) | 0.02 (41 ep.) | 0.50 (40 ep.) | 0.73 (41 ep.) |
| iron pickaxes crafted | 5/50 | 5/50 | 8/50 | 5/50 | 3/50 | 2/50 | 0/50 | 4/50 | 6/50 |
| deaths before find_iron / during find_iron | 10 / 21 | 10 / 11 | 10 / 9 | 9 / 4 | 10 / 4 | 10 / 3 | 9 / 1 | 10 / 3 | 9 / 4 |
| *secondary:* iron ore / 1000 find_iron steps | 0.116 | 0.090 | 0.128 | 0.061 | 0.053 | 0.041 | 0.003 | 0.056 | 0.094 |
| *secondary:* find_iron steps per episode that reached it | 8,593 | 12,171 | 8,567 | 9,982 | 10,287 | 10,286 | 7,978 | 8,972 | 7,798 |

Paired by seed against random (95% interval, P(difference ≤ 0); 20,000 resamples of the 50 seeds):

| run − random | episodes with ≥ 1 ore | ore per episode | *secondary:* ore / 1000 steps |
|---|---|---|---|
| bc_iron_all | +6 (-3, +15), P 0.11 | +0.08 (-0.32, +0.50), P 0.38 | -0.026 (-0.095, +0.034), P 0.81 |
| ppo_200k | +2 (-7, +11), P 0.37 | +0.08 (-0.36, +0.54), P 0.39 | +0.012 (-0.071, +0.102), P 0.40 |
| dqfd_f_pretrain | -7 (-16, +2), P 0.94 | -0.30 (-0.72, +0.14), P 0.92 | -0.055 (-0.123, +0.005), P 0.97 |
| dqfd_f_final | -7 (-16, +2), P 0.94 | -0.36 (-0.78, +0.06), P 0.96 | -0.063 (-0.132, -0.001), P 0.98 |
| dqfd_dparity_final | -10 (-18, -2), P 1.00 | -0.46 (-0.84, -0.08), P 0.99 | -0.075 (-0.143, -0.020), P 1.00 |
| dqfd_e_final | -17 (-24, -10), P 1.00 | -0.78 (-1.10, -0.48), P 1.00 | -0.113 (-0.175, -0.067), P 1.00 |
| dqfd_e_pretrain | -12 (-19, -5), P 1.00 | -0.40 (-0.82, +0.02), P 0.97 | -0.061 (-0.127, +0.002), P 0.97 |
| dqfd_d_final | -5 (-14, +4), P 0.89 | -0.20 (-0.62, +0.22), P 0.84 | -0.023 (-0.100, +0.048), P 0.74 |
