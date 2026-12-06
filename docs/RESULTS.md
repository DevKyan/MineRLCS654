# Results

[← Back to README](../README.md)

All numbers are copied from `staged_agent/RESULTS.md`, [`staged_agent/README.md`](../staged_agent/README.md),
COMPARE_PLAN.md, [`dqfd/results_iron/report_G.md`](../dqfd/results_iron/report_G.md) and NOTES_IRON.md. None
were recomputed here. `staged_agent/RESULTS.md` (the results log), COMPARE_PLAN.md and NOTES_IRON.md (the lab
notebook) are kept privately, together with the experiment scripts, the comparison arms and the DQfD tooling
that produced these numbers; the pre-registrations are quoted in [PREREGISTRATION.md](PREREGISTRATION.md).
The whole-pipeline CSVs are in this repository: `staged_agent/results/final210.csv`,
`staged_agent/results/final210_dqfd.csv`, `staged_agent/baselines/full210/results.csv`.

**Whole pipeline from spawn**: the table is in the [README](../README.md#headline-result).
On the same seeds, the DQfD final 210 had ≥ 1 iron ore in 17/210 episodes and 3 iron ore in 6/210.
Entry G had 61/210 and 29/210 (`NOTES_IRON.md`, Config G section).

**find_iron, held-out seeds 100–149** (`--start find_iron`, 50 episodes each)

| | random macros | BC `iron_all` | macro PPO 200k | PPO random-init |
|---|---|---|---|---|
| iron ore / 1000 find_iron steps | 0.093 | 0.076 | **0.137** | 0.101 |
| episodes with ≥ 1 iron ore | 20/50 | 13/50 | 20/50 | 23/50 |
| iron pickaxes | 6/50 | 1/50 | 5/50 | 6/50 |

No policy is clearly better than random macros at finding iron. PPO 200k − BC is the clearest
difference measured (ore rate P(≤ 0) = 0.03).

**find_iron DQfD, seeds 200–249** (`dqfd/results_iron/report_G.md`, ≥ 1 iron ore / 50)

random 18, BC 24, PPO 200k 20, DQfD G pretrain 19, G final 8, F final 11, E final 1, D final 13.
No DQfD arm is clearly better than the baselines on this metric (paired intervals in
`report_G.md`). Online training hurt G (final − pretrain −0.22, interval −0.36 to −0.08).

**Controller comparison, seeds 600–699** (`COMPARE_PLAN.md`): with PPO 200k in find_iron,
reached find_iron was 40% with K2 and 50% with K3. Full 2x2 report (unedited `compare_2x2.py`
output, all four cells, 100 paired seeds; the script and the cell CSVs are kept privately): [`docs/RESULTS_2x2.md`](RESULTS_2x2.md).
All four 2x2 cells ran with chop relax **off** (log target 6 for the whole chop stage), so the
weights contrast (PPO vs BC) was measured with relax off. final210 (entry G) and e2e (entry D) ran
with relax on.

| 100 episodes, seeds 600–699 | PPO x K2 | PPO x K3 | BC x K2 | BC x K3 |
|---|---|---|---|---|
| reached find_iron | 40 | 50 | 40 | 45 |
| ≥ 1 iron ore in find_iron | 16 | 27 | 11 | 16 |
| iron pickaxe | 7 | 12 | 4 | 3 |
| chop relax | OFF | OFF | OFF | OFF |

**Relax-ON ablation of the K3 cells, seeds 600–699** (ablation, exploratory): the PPO x K3 and
BC x K3 cells re-run with chop relax **on**, paired by seed against the relax-off K3 cells above.
Report (unedited `compare_relax.py` output): [`docs/RESULTS_relax.md`](RESULTS_relax.md).
The CSVs named below are kept privately (chunks merged into one CSV per cell).

| 100 episodes, seeds 600–699 | PPO x K3 | BC x K3 |
|---|---|---|
| relax OFF (2x2 cell) | `cmp600_v3_{a..d}` | `cmpbc600_v3_{a..d}` |
| relax ON (ablation) | `relax600_ppo_k3_{a..d}` | `relax600_bc_k3_{a..d}` |

**Chop, BC vs PPO** (`staged_agent/README.md`, 60 worlds): BC `chop_all` 35% vs PPO `potato.zip`
32%, paired p = 0.82.
