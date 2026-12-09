# Diamonds in the Rough: A Staged Agent for MineRL ObtainDiamond

CS 654 (Reinforcement Learning, San Diego State University) project. The agent tries to obtain a
diamond in `MineRLObtainDiamond-v0` (MineRL 0.4.4, the 2021 Intro track setting). It reads its current
subtask from the inventory: a scripted controller handles crafting, smelting and digging, and learned
policies handle the three search subtasks (chop trees, find iron, and the search part of find
diamond). We compared BC and PPO for chop, and BC, macro-action PPO and DQfD for find iron, on fixed
seeds paired by seed. The final agent makes an iron pickaxe in 11.4% of 210 episodes; no episode
obtained a diamond.

## Quick start

**Reproduce the headline numbers** (seconds, no Minecraft; any Python 3.7+, standard library only;
python below means Python 3; on Ubuntu, where only python3 exists, type python3.):

```bash
cd staged_agent
python scripts/final210_report.py results/final210.csv --baseline baselines/full210/results.csv
python scripts/final210_report.py results/final210_dqfd.csv
```

This prints the final run (`reached find_iron | 127/210 | 60.5%`, `iron pickaxe | 24/210 | 11.4%`),
the Original run next to it, and the DQfD find iron run (`iron pickaxe | 5/210 | 2.4%`).
[docs/RESULTS.md](docs/RESULTS.md) gives the command behind every other number in the report.

**Run the mock tests** (seconds, no Minecraft; needs numpy):

```bash
python -B tests/run_tests.py      # 74 of 74 checks (71 without OpenCV)
```

**Play one episode** with the final configuration: the *Docker* commands under *Setup* (about
15 minutes, most of it Minecraft start-up).

## Pipeline

```
 spawn
   |
   v
 [chop]          learned: BC bc_all_s2_e6.pth                  -> 6 logs (5 after step 2500, 4 after 3500)
   |
 [craft_wood]    controller: planks, sticks, table, wooden pickaxe
 [get_stone]     controller: dig down until 11 cobblestone (stall recovery, water check, drop-in)
 [craft_stone]   controller: stone pickaxe, furnace
   |
   v
 [find_iron]     learned: macro PPO 200k (iron_ppo_final.zip)  -> 3 iron ore
   |
 [craft_iron]    controller: smelt, iron pickaxe
   |
   v
 [find_diamond]  controller digs to bedrock, then learned: BC diamond_all.pth  -> diamond
```

The subtask is read from the inventory on every step, so a lost tool or used-up wood sends the
episode back to the right subtask by itself. Details: [staged_agent/README.md](staged_agent/README.md).

## Headline result

Share of 210 episodes reaching each stage (the report's stage table, key rows). Every column uses the
final controller (K3), BC for chop and find diamond, and the same seeds (800–1009), so the columns are paired by seed. Besides the find iron policy, they differ in BC's random action sampling, the date they ran, and, for DQfD, its own evaluation adapters (not in this repository).

| | BC find iron | **Final: macro PPO find iron** | DQfD find iron |
|---|---|---|---|
| Reached find iron | 129 (61.4%) | 127 (60.5%) | 124 (59.0%) |
| 3 iron ore | 20 (9.5%) | **29 (13.8%)** | 6 (2.9%) |
| Iron pickaxe | 18 (8.6%) | **24 (11.4%)** | 5 (2.4%) |
| Diamond | 0 | 0 | 0 |
| Died | 65 (31.0%) | 78 (37.1%) | 36 (17.1%) |

**Macro PPO vs BC for find iron.** On seeds 800–1009, paired by seed, macro PPO collected 3 iron
ore in 29 episodes against 20 for BC (+4.3 points, 95% bootstrap interval −1.9 to +10.0) and made
an iron pickaxe in 24 against 18 (+2.9 points, −2.9 to +8.6). Both intervals include zero, so in
the final configuration macro PPO is ahead of BC but not clearly better. This matches seeds 600–699
with the relaxed chop target on, where the two were level (3 iron ore in find iron 11 vs 11); the
larger gap there with the target off (17 vs 3) does not carry over to the final configuration.
The BC column comes from a CSV reconstructed from the run's log
(`staged_agent/results/final210_bc_reconstructed.csv`): it has every episode's stages, end reason
and reward but not the per-item columns, so its "3 iron ore" is "reached craft iron" (the same
count in every full CSV here). Recomputed by
`python scripts/paired_210.py results/final210_bc_reconstructed.csv results/final210.csv`
(from `staged_agent/`).

**DQfD column.** It uses the DQfD Config D final weights, which did not meet their pre-set validity
gate on seeds 200–249: on 1 of 50 seeds (240) the scripted play before find iron differed from the
baseline runs ([dqfd/results_iron/report_D.md](dqfd/results_iron/report_D.md)). The DQfD find iron
code and weights are not in this repository, so this column can be recomputed from its CSV but not
re-run.

For reference, the Original pipeline (older controller K1, BC find iron, seeds 0–209) reached find
iron in 90 episodes (42.9%) and made 11 iron pickaxes (5.2%); it used other seeds and code, so that
comparison is descriptive. The PPO and DQfD columns are recomputed from the CSVs in this repository by
`staged_agent/scripts/final210_report.py`, the BC column by `staged_agent/scripts/paired_210.py`,
and the 600–699 counts by `staged_agent/scripts/iron_counts.py`
(standard library only). The paired comparison of BC and
macro PPO on seeds 600–699, the relaxed chop target and the other results are in
[docs/RESULTS.md](docs/RESULTS.md); known limitations are in [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Setup

### Docker

The image `aalpastor/minerl-env-verne:0.4.4` holds Java 8, Xvfb and patched MineRL 0.4.4 in a
Python 3.9 venv (`/opt/minerl-venv`). That venv runs the mock tests and the report scripts. It
cannot load the macro PPO model (saved with stable-baselines3 1.0rc0), so the smoke episode runs
in the Python 3.7 env of every reported run (`environment-py37.yml`), created inside the
container. The image holds no code: mount the repository. From the repository root:

```bash
IMG=aalpastor/minerl-env-verne:0.4.4
docker pull $IMG

# mock tests and headline report (no Minecraft, seconds)
docker run --rm -v "$PWD:/workspace" -w /workspace/staged_agent $IMG \
    /opt/minerl-venv/bin/python -B tests/run_tests.py
docker run --rm -v "$PWD:/workspace" -w /workspace/staged_agent $IMG \
    /opt/minerl-venv/bin/python scripts/final210_report.py results/final210.csv --baseline baselines/full210/results.csv
```

**Optional: one smoke episode with the final configuration (30–60 min the first time).**
Open a shell in the container; the env lives only as long as this container:

```bash
docker run --rm -it -v "$PWD:/workspace" -w /workspace $IMG bash
```

Inside it:

```bash
# 1. Python 3.7 env without its PyPI MineRL line (5-15 min)
grep -v 'minerl==0.4.4' environment-py37.yml > /tmp/env-py37.yml
/opt/conda/bin/conda env create -f /tmp/env-py37.yml
PY37=/opt/conda/envs/minerl-2021-py37/bin/python

# 2. The image's patched MineRL, built for Python 3.7 (copied: the build writes into it; 10-30 min)
cp -a /opt/minerl-build/minerl-0.4.4 /tmp/minerl-py37
$PY37 -m pip install --no-build-isolation --no-deps /tmp/minerl-py37

# 3. One episode (writes staged_agent/results/smoke.csv)
cd staged_agent
LIBGL_ALWAYS_SOFTWARE=1 xvfb-run -a -s "-screen 0 1024x768x24" $PY37 run_agent.py test \
    --name smoke --start spawn --episodes 1 --seed-start 9000 \
    --chop bc:models/bc_all_s2_e6.pth --temperature 1.0 --chop-logs 6 \
    --find-iron macro:models/iron_ppo/iron_ppo/iron_ppo_final.zip --find-diamond bc:models/diamond_all.pth
```

The container runs as uid 1000, so the mounted folder must be writable by that user (true on most
single-user Linux and WSL machines). On Apple Silicon add `--platform linux/amd64` to `docker run`.

### Without Docker

Every reported run used the conda env `minerl-2021-py37` (Python 3.7.12, MineRL 0.4.4, gym 0.19.0,
torch 1.13.1, stable-baselines3 1.0rc0), exported to `environment-py37.yml`. Full setup (system
packages, Java 8, the MineRL 0.4.4 build fix): [staged_agent/README.md, *Setup*](staged_agent/README.md#setup-ubuntu-2404-or-wsl-python-37-env-minerl-2021-py37).

## Running

### Mock tests (no Minecraft, no Java)

```bash
cd staged_agent
python -B tests/run_tests.py      # 74 checks; needs numpy (OpenCV optional)
```

### Smoke evaluation (one episode)

```bash
cd staged_agent
python run_agent.py test --name smoke --start spawn --episodes 1 --seed-start 9000 \
    --chop bc:models/bc_all_s2_e6.pth --temperature 1.0 --chop-logs 6 \
    --find-iron macro:models/iron_ppo/iron_ppo/iron_ppo_final.zip --find-diamond bc:models/diamond_all.pth
```

Needs Minecraft (Java 8 and a display, see *Setup*). Writes `results/smoke.csv`. Seeds 9000+ are smoke
seeds, never reported. `python run_agent.py test` without these options uses the defaults in
`run_agent.py` (`chop_all.pth`, BC `iron_all.pth`, no find diamond policy), which is **not** the final
configuration.

The final run is the same command on seeds 800–1009, in 7 chunks of 30 (`--seed-start 800
--episodes 30`, then 830, and so on). BC policies sample their actions, so a re-run gives close, not
identical, numbers.

## Repository map

| path | what |
|---|---|
| [`staged_agent/`](staged_agent/README.md) | The agent: `run_agent.py` (entry point), controllers, policy loaders, `models/` (weights, with `SHA256SUMS`), `results/` (result CSVs, [README](staged_agent/results/README.md)), `tests/` (mock tests), `bc-training/` (BC training), `scripts/` (`final210_report.py`, `iron_counts.py`, `compare_2x2.py`, `compare_relax.py`, `full_bc_run.sh`, `patch_minerl_build.py`) |
| [`docs/`](docs/RESULTS.md) | [Results](docs/RESULTS.md) (follows the report), [naming](docs/NAMING.md) (report names, CSVs, controllers K0–K3, weights, metrics), [limitations](docs/LIMITATIONS.md), [evaluation protocol](docs/EVAL_PROTOCOL.md) |
| [`ppo/`](ppo/README.md) | **Archival.** PPO training code snapshots, for reading (not importable): the find iron macro PPO trainer and the chop PPO experiments |
| [`dqfd_treechop/`](dqfd_treechop/README.md) | **Archival.** The DQfD Treechop agent (report section *DQfD Training and Experiments*): code in `agent/`, its Dockerfile and setup guide. Not used by the staged agent |
| `dqfd/results_iron/` | **Archival.** Reports of the find iron DQfD configurations; the DQfD find iron code is not in this repository |
| [`standalone/`](standalone/README.md) | **Archival.** The original single-handoff agent (learned chop, then a script), unchanged |
| `environment-py37.yml` | The conda env of every reported run |
| `Dockerfile.verne`, `requirements-py39-working.txt` | Build the Docker image of *Setup* (the image is already on Docker Hub, so building is optional) |

## Team

- **Jordan Spencer**: staged agent, team controllers, advanced logging, find diamond BC.
- **Ryan Heavner**: basic controller, PPO chop, find iron macro PPO, find iron DQfD, evaluations.
- **Alvaro Espinoza**: DQfD Treechop and the original DQfD structure.
- **Jorge Nunez**: original BC tree chopping and the improved BC training environment.

## Upstream

This repository started as a fork of KarolisRam's
[MineRL2021-Intro-baselines](https://github.com/KarolisRam/MineRL2021-Intro-baselines) (MIT,
see `LICENSE`), the intro baselines for the MineRL 2021 Diamond competition. They include
contributions by Costa Huang (CleanRL-derived PPO code) and Anssi Kanervisto. The BC training code
in `staged_agent/bc-training/` and the `standalone/` agent build on those baselines.