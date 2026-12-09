# Names used in this repository and the report

[← Back to README](../README.md)

## Runs

| report name | repository name | CSV | seeds |
|---|---|---|---|
| Original | full210, 210 baseline | `staged_agent/baselines/full210/results.csv` | 0–209 |
| Final (macro PPO find iron) | final210, entry G | `staged_agent/results/final210.csv` | 800–1009 |
| DQfD find iron | final210_dqfd | `staged_agent/results/final210_dqfd.csv` | 800–1009 |
| BC find iron | final210_bc | `staged_agent/results/final210_bc_reconstructed.csv` (reconstructed from the run's log) | 800–1009 |
| Find iron policy inside the full agent, BC / macro PPO, final controller | 2x2 cells BC x K3 / PPO x K3 | `cmpbc600_v3.csv` / `cmp600_v3.csv` | 600–699 |
| the same, earlier controller | 2x2 cells BC x K2 / PPO x K2 | `cmpbc600_v2.csv` / `cmp600_v2.csv` | 600–699 |
| Relaxed chop target, PPO / BC | relax ablation | `relax600_ppo_k3.csv` / `relax600_bc_k3.csv` | 600–699 |

All CSVs are in `staged_agent/results/` unless shown otherwise. In CSV names, `v2` / `v3` / `k3` name
the controller (K2 / K3), `cmp` is the macro PPO find iron policy and `cmpbc` the BC one. "Entry D"
(seeds 500–599) and the DQfD "Config B–G" names appear only in archived files (`dqfd/results_iron/`);
the DQfD find iron run uses the Config D final weights.

## Controllers

| label | report | code |
|---|---|---|
| K0 | – | upstream baseline script: fixed 2,000-step chop phase, then a fixed action sequence. Team variant: `standalone/controllers.py` |
| K1 | "original" / "older" controller | `ppo/staged_agent_ppo_attempt/controllers.py` (copy of `origin/ppo_attempt`, 7790cab) |
| K2 | K2, "earlier controller": adds stall detection and recovery in get stone | team controller at bbba99f; not in this repository |
| K3 | K3, final controller: water check, table in front after chop, drop-in shuffle, dig to bedrock | `staged_agent/controllers.py` |

## Weights

| file | subtask | policy spec |
|---|---|---|
| `bc_all_s2_e6.pth` | chop: BC, longer training (the final chop policy) | `bc:models/bc_all_s2_e6.pth` |
| `chop_all.pth` | chop: BC, first model (shorter training) | `bc:models/chop_all.pth` |
| `iron_all.pth` | find iron: BC | `bc:models/iron_all.pth` |
| `iron_ppo/iron_ppo/iron_ppo_final.zip` | find iron: macro PPO, 200,000 steps ("PPO 200k", the final find iron policy) | `macro:models/iron_ppo/iron_ppo/iron_ppo_final.zip` |
| `diamond_all.pth` | find diamond: BC | `bc:models/diamond_all.pth` |
| `standalone/potato.zip`, `standalone/another_potato.pth` | chop PPO and BC of the original single-handoff agent | `ppo:../standalone/potato`, `bc:../standalone/another_potato.pth` |

All weights are in `staged_agent/models/` unless shown otherwise.

## Metrics

| name | meaning |
|---|---|
| reached *stage* | the episode entered that stage at least once (`furthest_stage`) |
| chop success | reached craft wood |
| 3 iron ore (episode) | at least 3 iron ore gained over the whole episode (`gained`); used in the README and by `final210_report.py` |
| ≥ 1 / 3 iron ore in find iron | iron ore gained while in find iron (`stage_gained`); used in the find iron comparisons and by `compare_2x2.py` |
| iron pickaxe | an iron pickaxe was made; the same as reaching find diamond |
| relaxed chop target | the chop target drops from 6 logs to 5 at chop step 2,500 and to 4 at 3,500 (`CHOP_LOGS_RELAX`); on in Original, Final and DQfD find iron; off in the 600–699 cells except the two relax runs |
| find iron start | `--start find_iron`: the episode starts with what a full run holds after craft wood, so nearly every episode reaches find iron |