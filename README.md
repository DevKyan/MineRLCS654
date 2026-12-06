# MineRL Staged Agent: Learned Policies + Inventory-Aware Controllers

CS654 project. The goal is a Minecraft agent that gets as far as possible toward a diamond in
`MineRLObtainDiamond-v0` (MineRL 0.4.4, 2021 competition). We split the episode into seven stages:
learned policies handle the stages that need vision, and an inventory-aware scripted controller
handles crafting, placing and digging. Each learned stage is evaluated against the alternatives
(BC, PPO, macro PPO, DQfD, random macros) on fixed, pre-registered seeds.


## Start here

- Pipeline entry point: `staged_agent/run_agent.py` (commands under *Quickstart* below).
- Setup: [*Setup* in staged_agent/README.md](staged_agent/README.md#setup-ubuntu-2404-or-wsl-python-37-env-minerl-2021-py37) and `environment-py37.yml`.
- Headline report: `staged_agent/scripts/final210_report.py` recomputes the three whole-pipeline rows
  below from the CSVs in this repository (see *Headline result*).

**What is in this repository and what is not.** This repository holds the pipeline code, the trained
weights it runs, the mock tests, the headline result CSVs and the reports. The full experiment
scripts (Minecraft job queues, comparison and diagnostic scripts), the frozen comparison arms
(K2 / K3 harness copies), the DQfD experiment tooling (training, evaluation, report scripts and
their tests) and the lab notebook are kept privately. The numbers in this README and in `docs/`
come from them.

## Pipeline

```
 spawn
   |
   v
 [chop]          learned: BC bc_all_s2_e6.pth (or PPO)      -> 6 logs (5 after step 2500, 4 after 3500)
   |
 [craft_wood]    controller: planks, sticks, table, wooden pickaxe
 [get_stone]     controller: dig down until 11 cobblestone (stall recovery, water checks)
 [craft_stone]   controller: stone pickaxe, furnace
   |
   v
 [find_iron]     learned: macro PPO 200k (iron_ppo_final.zip) | BC iron_all.pth | DQfD  -> 3 iron ore
   |
 [craft_iron]    controller: smelt, iron pickaxe
   |
   v
 [find_diamond]  controller digs to bedrock, then learned: BC diamond_all.pth  -> diamond
```

The stage is read from the inventory on every step, so a lost tool or used-up wood sends the
episode back to the right stage by itself. See `staged_agent/README.md` for details.

## Headline result

**Whole pipeline from spawn**

| run | seeds | n | reached find_iron | iron pickaxe | reached find_diamond | diamond | died |
|---|---|---|---|---|---|---|---|
| full210 baseline (BC chop, BC `iron_all` find_iron, older controllers) | 0–209 | 210 | 42.9% | 5.2% (11) | 5.2% | 0 | 20.0% |
| Entry D (BC chop, macro PPO 200k find_iron, no find_diamond policy) | 500–599 | 100 | 53% | 13% (13) | – | – | 25% |
| **Entry G, final 210** (bc_all_s2_e6 chop,PPO 200k, BC find_diamond) | 800–1009 | 210 | **60.5%** (53.7–66.8) | **11.4%** (24) | **11.4%** | **0** (≤ 1.8%) | 37.1% |
| DQfD final 210 (Config D final weights in find_iron; otherwise as entry G) | 800–1009 | 210 | – | 5 of 210 | – | 0 | – |

More results and their sources: [docs/RESULTS.md](docs/RESULTS.md).

Reproduce the three spawn rows (entry G, full210 baseline, DQfD final 210) from the CSVs in this repository
(standard library only):

```bash
cd staged_agent
python scripts/final210_report.py results/final210.csv --baseline baselines/full210/results.csv
python scripts/final210_report.py results/final210_dqfd.csv
```

Entry D (seeds 500–599) ran in harness v2; its CSV is kept privately.

**Controller 2x2 and relax ablation, seeds 600–699.** The 2x2 (find_iron weights PPO 200k / BC
`iron_all` x controller K2 / K3, [docs/RESULTS_2x2.md](docs/RESULTS_2x2.md)) ran all four cells
with chop relax **off**, so its weights contrast was measured with relax off. The relax-ON
ablation (exploratory) re-runs the two K3 cells with relax **on**:
[docs/RESULTS_relax.md](docs/RESULTS_relax.md). Both reports are archived script output; the
comparison arms, queue and report scripts and the per-cell CSVs behind them are kept privately.

| cell | PPO x K2 | PPO x K3 | BC x K2 | BC x K3 |
|---|---|---|---|---|
| 2x2 | relax OFF | relax OFF | relax OFF | relax OFF |
| relax ablation | – | relax ON | – | relax ON |

## Quickstart

Environment: conda env `minerl-2021-py37` (Python 3.7.12, MineRL 0.4.4, gym 0.19.0, torch 1.13.1,
stable-baselines3 1.0rc0), exported to `environment-py37.yml`. Full setup (system packages, Java 8,
the MineRL 0.4.4 build fix, dataset): [staged_agent/README.md, *Setup*](staged_agent/README.md#setup-ubuntu-2404-or-wsl-python-37-env-minerl-2021-py37).
The packed env archive and the data are listed in [weights/MANIFEST.md](weights/MANIFEST.md).

### Mock tests (no Minecraft, no Java)

```bash
cd staged_agent
python -B tests/run_tests.py                                 # 74 checks
```

The pytest suites for the DQfD adapter, the queue scripts and the DQfD package (61 + 305 tests) are
kept privately with that tooling.

### Smoke evaluation (one episode, smoke seed)

```bash
cd staged_agent
python run_agent.py test --name smoke --start spawn --episodes 1 --seed-start 9000 \
    --chop bc:models/bc_all_s2_e6.pth --temperature 1.0 --chop-logs 6 \
    --find-iron macro:models/iron_ppo/iron_ppo/iron_ppo_final.zip --find-diamond bc:models/diamond_all.pth
```

Needs Minecraft (Java 8 and a display, see *Setup*). Writes `results/smoke.csv`. Seeds 9000+ are
smoke seeds, never reported. The same command on seeds 800–1009 (run as 7 chunks of 30,
`--seed-start 800 --episodes 30` and so on) is the entry G configuration.

## Repository map

| path | what |
|---|---|
| [`staged_agent/`](staged_agent/README.md) | The harness (v3): `run_agent.py` entry point, controllers, policy loaders, `models/`, BC training (`bc-training/`), `scripts/` (`final210_report.py`, `full_bc_run.sh`, `patch_minerl_build.py`) |
| [`standalone/`](standalone/README.md) | The original single-handoff hybrid agent (PPO/BC chop + script), unchanged; its stock weights `potato.zip` and `another_potato.pth` |
| [`ppo/`](ppo/README.md) | PPO training code snapshots, for reading (not importable): `train_ppo_iron_run_agent_v2.py` (`train-ppo-iron`, which trained PPO 200k; its modules are `staged_agent/{iron_env,reward,iron_policy,macros}.py`), `staged_agent_ppo_attempt/` (chop PPO fine-tune, 7790cab) and `standalone_finetune/` (Treechop PPO experiments) |
| `dqfd/results_iron/` | The find_iron DQfD reports `report_{B,C,D,DCURVE,E,F,G,R1}.md` (archived script output). The DQfD code, scripts, tests and per-seed CSVs are kept privately |
| [`weights/`](weights/MANIFEST.md) | Every weight file in git and every large file kept out, with sha256 |
| [`docs/`](docs/RESULTS.md) | Results, pre-registrations, naming, limitations, protocol, provenance |
| `environment-py37.yml` | `conda env export -n minerl-2021-py37 --no-builds` of the env every reported run used |
| results | `staged_agent/results/final210.csv` (entry G), `staged_agent/results/final210_dqfd.csv` (DQfD final 210), `staged_agent/baselines/full210/results.csv` (full210 baseline). Every other result CSV (comparison cells, relax ablation, DQfD per-seed CSVs, smoke runs) is kept privately |
| tests | `staged_agent/tests/` (mock env, no Minecraft) |

## More

- Results: [docs/RESULTS.md](docs/RESULTS.md), [docs/RESULTS_2x2.md](docs/RESULTS_2x2.md), [docs/RESULTS_relax.md](docs/RESULTS_relax.md), [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md) (excerpts from the lab notebook NOTES_IRON.md, NOTES.md, COMPARE_PLAN.md and the results log `staged_agent/RESULTS.md`, all kept privately)
- Protocol: [docs/EVAL_PROTOCOL.md](docs/EVAL_PROTOCOL.md)
- Naming and limits: [docs/NAMING.md](docs/NAMING.md) (K0–K3, weights), [docs/LIMITATIONS.md](docs/LIMITATIONS.md)
- Weights: [weights/MANIFEST.md](weights/MANIFEST.md), [docs/PROVENANCE.md](docs/PROVENANCE.md)
- Kept privately: the experiment queue and report scripts, the frozen comparison arms, the DQfD tooling and the lab notebook. The numbers in the docs come from them.

## Team

- **Jordan Spencer**: staged agent, team controllers,advanced logging,find_diamond BC.
- **Ryan Heavner**: basic controller,PPO Chop,find_iron macro PPO,find_iron DQfD, evaluations.
- **Alvaro**: DQfD Wood chopping and original DQfD Structure.
- **Jorge**: BC Treechopping original and better BC Training Envrionment

## Upstream

This repository started as a fork of KarolisRam's
[MineRL2021-Intro-baselines](https://github.com/KarolisRam/MineRL2021-Intro-baselines) (MIT,
see `LICENSE`), the intro baselines for the MineRL 2021 Diamond competition. They include
contributions by Costa Huang (CleanRL-derived PPO code) and Anssi Kanervisto. The BC training code
in `staged_agent/bc-training/baselines_2021/` and the `standalone/` agent build on those baselines.
The upstream history is kept in this branch.
