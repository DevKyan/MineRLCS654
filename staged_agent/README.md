# MineRL Staged Agent: Learned Policies + Inventory-Aware Controller

A staged version of the hybrid agent in `../standalone/`. Instead of one handoff from a learned policy to a script, the episode is split into seven stages that go all the way toward a diamond. Learned policies (behavioral cloning by default, PPO also works) handle the stages that need vision; an inventory-aware scripted controller handles crafting, placing and digging.

Everything runs from this folder. Nothing in `../standalone/` is changed; its stock weights are used from there.

Evaluated on `MineRLObtainDiamond-v0`.

## Original Baseline Recipe (full210, from `ppo_attempt`)

_Merged from the `ppo_attempt` branch README (commit 7790cab). That branch's history is recorded in this branch. Its result CSV is in this repository (`baselines/full210/results.csv`); its run script `run_full210.sh`, the helpers `summarize_chop.py` and `wood_progress_env.py`, the PPO chop CSVs in `baselines/full210/` and the PPO chop model `models/ppo_diamond_wood.zip` are kept privately with the other experiment scripts. The text below describes that branch's harness; in this tree `CHOP_LOGS_RELAX` is the default in `run_agent.py`._

This is the original version of the staged agent and the recipe behind the 210-episode full-pipeline baseline (seeds 0-209, from spawn). The team's current version of the staged agent is on the `staged-bc` branch; this branch keeps the baseline recipe separate so its numbers can be reproduced.

**Baseline result (210 episodes):** enough wood 62% (131/210; 36-40% with the strict 6-log target), reached `find_iron` 43%, iron pickaxe 5.2% (11/210), diamond 0%. The earlier 210-episode run in the team's report had 29%, 15% and 2.4%.

**What is different from the original staged-bc setup**

| Area | Original staged-bc | This baseline |
|---|---|---|
| Chop model | `chop_all.pth` (3 epochs) | `bc_all_s2_e6.pth`: 6 epochs, all data sources including Treechop, sampling temperature 1.0 |
| Chop budget | default | 4,000 steps |
| Log target | always 6 logs | 6 logs, relaxed to 5 after step 2,500 and 4 after step 3,500 (`CHOP_LOGS_RELAX`) |
| `get_stone` | team version | a variant with its own stall detection and recovery |

It was run with `run_full210.sh` (kept privately): the 210 episodes in four chunks with `bc_all_s2_e6.pth` for chop and `iron_all.pth` for `find_iron`, that is `python run_agent.py test --chop bc:models/bc_all_s2_e6.pth --find-iron bc:models/iron_all.pth` per chunk. `python scripts/final210_report.py results/final210.csv --baseline baselines/full210/results.csv` prints its rates next to entry G's.

**Caveats:** the seed range (0-209) is assumed to match the team's; log counts are lower bounds because one entry is stored per step even when two logs arrive together; episodes that finish chop with fewer than 6 logs convert worse after `find_iron`, but that is confounded with chopping late; and this version does not include the team's later changes (`--start find_iron`, frame stacking, the `get_stone` retry, the extra CSV columns).

The PPO chop runs (`baselines/full210/ppo_best_ppo_diamond_wood_50.csv`, kept privately: 50 episodes, 32% reached craft_wood, 20% reached find_iron; `baselines/full210/ppo_reference_ppo_original_wood50.csv`, kept privately: the original PPO baseline, 26%) are the PPO comparison for the BC chop stage. They are within noise of each other at 50 episodes.


## How It Works

The inventory decides the stage; the stage decides who acts.

| Stage | Who acts | Done when |
|---|---|---|
| `chop` | learned policy | enough wood (`CHOP_LOGS` logs' worth) |
| `craft_wood` | controller (swims to dry ground first if it sees water below; places the table in front, trying 4 directions, and under the feet only as a last resort; takes the table back) | wooden pickaxe crafted |
| `get_stone` | controller (digs straight down, on dry ground; if digging stalls, first shuffles to drop into its hole, then moves and retries, up to 3 spots) | at least 11 cobblestone |
| `craft_stone` | controller | stone pickaxe (and furnace) crafted |
| `find_iron` | learned policy | at least 3 iron ore |
| `craft_iron` | controller | iron pickaxe crafted (smelts the ore first) |
| `find_diamond` | controller first, once per episode: digs straight down until the floor stops breaking (bedrock, y 0-4, inside the diamond band y 0-15); then the learned policy | diamond (the episode ends) |

1. **Stage from the inventory.** Each time round the loop, the stage is read from the inventory alone. That lets an episode recover by itself: if crafting uses up wood, the inventory says `chop` again; if the stone pickaxe wears out underground, it says `craft_stone` again and a new one is made.
2. **Learned stages.** The policy sees only the 64x64 image and picks one of 7 actions (attack, forward, forward+jump, four 10-degree camera turns). It runs until the inventory shows a different stage, or its step budget runs out.
3. **Scripted stages.** The controller confirms every craft, placement and equip by watching the inventory, so a failure names the exact step (for example `place crafting_table`). Each scripted stage gets 2 tries.
4. **Attack.** Attack is held on every step while chopping. Underground it is also held, except while the camera points more than 45 degrees up, because mining overhead drops sand and gravel on the agent.
5. **Placing blocks.** The table and furnace are placed under the agent's feet by jumping (the baseline trick). In a 2-block-high tunnel there is no room to jump, so they are placed on the floor in front instead.

## Results So Far

Early results of this harness, all on fixed seeds (the same worlds for every policy). The final
numbers are in the root [README](../README.md#headline-result) and [docs/RESULTS.md](../docs/RESULTS.md).

| What | Result |
|---|---|
| Chop, BC vs PPO (60 worlds, 5-log target) | BC `chop_all` 35%, baseline PPO `potato.zip` 32%: no detectable difference (paired p = 0.82) |
| Full pipeline (210 worlds, BC chop + BC find_iron, 6-log target) | 29% enough wood, 15% reached find_iron, **5 iron pickaxes (2.4%)** |
| Controller, once it has materials | stone pickaxe 32 of 32, iron pickaxe 5 of 5 |
| find_iron (32 episodes) | 5 iron pickaxes, 20 ran out of time, 7 died |

What we learned:

- **The world decides chopping more than the policy.** 52% of worlds defeated both BC and PPO: the policies recognize oak-like trees near spawn but not other species (acacia, dark oak) or far-away trees.
- **BC matches the PPO baseline at chopping** with minutes of training instead of hours, and also supplies the find_iron policy.
- **Two BC ideas did not help chopping:** labelling turns by summed camera movement, and color augmentation.
- **Underground, the agent mostly runs out of time rather than dying.** It mines about one block per 70 steps (a stone pickaxe needs about 12), so iron turns up too slowly.
- **The controller's weak points are physical:** digging fails in 39% of attempts (often into water), and 20% of episodes die while chopping (wolves, drowning, falls).

## Project Structure

| File | Purpose |
|---|---|
| `run_agent.py` | Entry point: `test` (staged evaluation) and `train-ppo`. All settings are in its `config`. |
| `evaluation.py` | The episode loop, `EpisodeStats` (what happened), `VideoRecorder`, CSV writing and the summary. |
| `stages.py` | Stage names and `current_stage(inventory)`. |
| `start_envs.py` | Other starting inventories (`--start`), e.g. `find_iron` for cheaper find_iron tests. |
| `controllers.py` | `ScriptController`: crafting, placing, digging and equipping for the scripted stages. |
| `agents.py` | Loads one policy per learned stage from a spec like `bc:<path>` or `ppo:<path>`. |
| `bc_agent.py` | `NatureCNN` and `BCAgent` (same as in `standalone/`). |
| `env_components.py` | Gym wrappers (`PovOnlyObservation`, `ActionShaping`) and helpers (`str_to_act`, `inventory_snapshot`). |
| `macro_agent.py` | The `macro:<zip>` find_iron policy (macro PPO, `IronPPO.load`); `macros.py` (macro actions), `iron_policy.py` (SB3 pieces). |
| `iron_env.py`, `reward.py` | find_iron macro PPO training environment and reward. The `train-ppo-iron` command that used them is not in this `run_agent.py`; its snapshot is `../ppo/train_ppo_iron_run_agent_v2.py` (for reading, see `../ppo/README.md`). |
| `models/` | Trained weights: the BC defaults, `bc_all_s2_e6.pth`, `diamond_all.pth` and the macro PPO `iron_ppo/iron_ppo/iron_ppo_final.zip` (see `../weights/MANIFEST.md`). |
| `check_env.py` | Checks the setup; `--launch` also starts Minecraft and measures speed. |
| `compare_results.py` | Prints several results CSVs side by side. |
| `results/`, `baselines/full210/` | Headline result CSVs (entry G, DQfD final 210, full210 baseline); see `results/README.md`. |
| `scripts/final210_report.py` | Report for the final 210-episode runs (Wilson intervals); reads only CSVs. |
| `bc-training/baselines_2021/` | BC data (`bc_data.py`, `segments.py`) and training (`train_bc.py`). |
| `bc-training/environment-2021.yml`, `requirements-2021.txt` | The team's earlier environment files (Python 3.8, env `minerl-2021`). Not the environment of the reported runs: use `../environment-py37.yml`. |
| `scripts/full_bc_run.sh` | Whole BC pipeline: checks, data, training, evaluation, comparison. |
| `scripts/patch_minerl_build.py` | Fixes the MineRL 0.4.4 build (see Setup). |
| `tests/` | Logic tests on a mock environment (no MineRL or Java needed). |

## Setup (Ubuntu 24.04 or WSL, Python 3.7, env minerl-2021-py37)

These are the steps that worked on a fresh Ubuntu 24.04 under WSL, without Docker. Every reported run used the conda env `minerl-2021-py37` (Python 3.7.12, Java 8), exported to `../environment-py37.yml`. On WSL, keep everything in your Linux home folder (`~`), not under `/mnt/c`.

1. **System packages** (virtual display, OpenGL, X11 libraries Minecraft needs):

    ```bash
    sudo apt update
    sudo apt install -y wget unzip git xvfb x11-utils x11-xserver-utils libgl1 libglu1-mesa \
        libgl1-mesa-dri mesa-utils libxrandr2 libxxf86vm1 libxtst6 libxi6 libxext6 libxrender1 \
        libxcursor1 libsm6 xauth
    ```

2. **Miniforge (conda):**

    ```bash
    wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash Miniforge3-Linux-x86_64.sh -b -p ~/miniforge3
    ~/miniforge3/bin/conda init bash && exec bash
    ```

3. **Python 3.7 environment `minerl-2021-py37`** (from this folder). `environment-py37.yml` pins every package, including `minerl==0.4.4`, which does not build from PyPI as is (step 4), so create the env without that line first:

    ```bash
    grep -v 'minerl==' ../environment-py37.yml > /tmp/environment-py37-no-minerl.yml
    conda env create -f /tmp/environment-py37-no-minerl.yml
    conda activate minerl-2021-py37
    ```

    Java 8 is not in the conda env: `sudo apt install -y openjdk-8-jdk` (the root `Dockerfile` does the same).

4. **MineRL 0.4.4.** Its Minecraft build needs a plugin (`MixinGradle dcfaf61`) that is no longer hosted, so point it at a community copy, then install from the patched source (10-30 minutes):

    ```bash
    git clone https://github.com/verityw/MixinGradle-dcfaf61.git ~/mixin-repo/MixinGradle-dcfaf61
    mkdir -p ~/minerl-build && cd ~/minerl-build
    pip download minerl==0.4.4 --no-deps --no-binary :all:
    tar -xzf minerl-0.4.4.tar.gz
    python <this folder>/scripts/patch_minerl_build.py ~/minerl-build/minerl-0.4.4 ~/mixin-repo
    pip install ~/minerl-build/minerl-0.4.4
    ```

5. **Dataset** (2019 MineRL data, Zenodo backup):

    ```bash
    mkdir -p ~/minerl-data && cd ~/minerl-data
    for f in MineRLTreechop-v0 MineRLObtainDiamond-v0 MineRLObtainIronPickaxe-v0; do
        wget -O "$f.zip" "https://zenodo.org/records/12659939/files/$f.zip?download=1"
        unzip -q "$f.zip"
    done
    ```

6. **Settings for every terminal** (add to `~/.bashrc`):

    ```bash
    conda activate minerl-2021-py37
    export MINERL_DATA_ROOT=~/minerl-data
    export DISPLAY=:99
    export LIBGL_ALWAYS_SOFTWARE=1
    pgrep -x Xvfb >/dev/null || (Xvfb :99 -screen 0 1024x768x24 >/dev/null 2>&1 &)
    ```

7. **Check:** from this folder, `python check_env.py --launch`. Every line should say `OK`.

Docker: the team's root `Dockerfile` has not been tested with this folder.

## Usage

### Evaluate

```bash
python run_agent.py test --name my_run
```

Plays `--episodes` episodes (default 50) on seeds `--seed-start` onward, prints each episode and a summary, and writes `results/my_run.csv`.

| Option | Meaning |
|---|---|
| `--chop`, `--find-iron`, `--find-diamond` | Policy for that stage: `bc:<path>`, `ppo:<path>`, or `none` (episode ends there) |
| `--episodes N`, `--seed-start S` | Seeds S to S+N-1 |
| `--chop-logs N` | Logs' worth of wood before crafting (default 6) |
| `--video DIR` | Save each episode as `DIR/seed<N>.mp4`, labelled with step, stage and reward |
| `--skip-existing` | Do nothing if the CSV already has enough episodes |
| `--temperature T` | BC sampling temperature (default 1.0); below 1 sharpens the choice, so unsure random turns mostly disappear |
| `--start find_iron` | Start with what a full run holds after `craft_wood` (wooden pickaxe, table, 3 logs, 3 planks, 2 sticks), so every episode digs, crafts a stone pickaxe and runs `find_iron` (default `spawn`: normal start). See `start_envs.py` |
| `--start find_diamond` | Start at spawn with an iron pickaxe and a stone pickaxe, so every episode digs to bedrock from the surface and runs `find_diamond` |

Long runs: use `tmux`, keep one terminal window open, and keep the computer awake.

### Test find_iron directly

```bash
python run_agent.py test --name iron_test --start find_iron --episodes 60
```

Only 15-20% of full runs reach `find_iron`. With `--start find_iron` nearly every episode does, starting from the same kind of spot (the bottom of the controller's shaft). `find_iron` gets about 2,000 more steps than in a full run, so use it to compare `find_iron` policies on the same seeds and report final numbers from full runs.

### Compare runs

```bash
python compare_results.py results/run_a.csv results/run_b.csv
```

Shows the mean reward (with standard error), how often each stage was reached, how episodes ended, and `find_iron` mining rates: blocks (cobblestone, stone, dirt, coal, iron ore) and iron ore per 1,000 `find_iron` steps, over all episodes including deaths (`-` for CSVs written before these columns existed). Runs on the same seeds compare directly.

### Train BC

From `bc-training/`:

```bash
python baselines_2021/bc_data.py --stage chop treechop diamond ironpickaxe --stats   # how much data
python baselines_2021/bc_data.py --stage chop treechop diamond ironpickaxe           # build the cache
python baselines_2021/train_bc.py --stage chop --name my_chop --data all
```

Stages: `chop`, `find_iron`, `find_diamond`. Each epoch prints validation loss next to the label entropy (it must end below it); the epoch with the lowest validation loss is kept as `outputs/bc/<stage>/<name>/model.pth`. Add `--augment` for color augmentation, `--max-updates N` to match another run's training, `--approach-weight 5` to weight the frames just before each log / iron ore / diamond the human gained (window: `--approach-min` to `--approach-steps` steps before the gain, default 0-40; for chop use 60-300 to skip the ~60 steps of chopping a log by hand). Every epoch also prints *approach accuracy* on those frames. `--evaluate MODEL.pth` only scores a saved model on the validation demos. `--stack N` gives the model N frames (now, 4, 8, ... steps back) instead of one; `BCAgent` reads N from the saved model, so stacked and single-frame models both work with `bc:<path>`.

`scripts/full_bc_run.sh` runs the whole pipeline (checks, caches, three chop/iron models, evaluation, comparison).

### Train PPO

```bash
python run_agent.py train-ppo --model-name potato_v2
```

Same training as `standalone/` (PPO on `MineRLTreechop-v0`). Evaluate it with `--chop ppo:potato_v2`.

### Tests

```bash
python tests/run_tests.py
```

Runs without MineRL, Java or PyTorch; expected `74 of 74 checks passed`.

## Configuration

All settings live in `config` in `run_agent.py`.

| Key | Default | Description |
|---|---|---|
| `ENV` | `MineRLObtainDiamond-v0` | Evaluation environment |
| `MAX_EPISODE_LEN` | `18_000` | Episode length limit (competition setting) |
| `EPISODES` | `50` | Episodes per `test` run |
| `SEED_START` | `0` | First seed |
| `CHOP_LOGS` | `6` | Logs' worth of wood before crafting starts |
| `HANDOFF_CONFIRM_STEPS` | `5` | Steps the stage must stay changed before a policy hands over |
| `MAX_CONTROLLER_FAILS` | `2` | Tries per scripted stage before the episode ends |
| `STAGE_BUDGET` | chop 4000, find_iron 8000, find_diamond 12000 | Steps per visit to a learned stage |
| `ALWAYS_ATTACK_STAGES` | all three learned stages | Stages where attack is held on every step |
| `ATTACK_UP_LIMIT` | find_iron 45, find_diamond 45 | No held attack while looking more than this many degrees up |
| `POLICIES` | chop `models/chop_all.pth`, find_iron `models/iron_all.pth` | Policy per learned stage |
| `DEVICE` | `cpu` | Device for the policies |
| `BC_TEMPERATURE` | `1.0` | BC sampling temperature (set by `--temperature`) |
| `RESULTS_DIR` | `results` | Where CSVs go |
| `RECORD_VIDEO_DIR` | `None` | Set by `--video` |
| `PPO_TRAIN_ENV` | `MineRLTreechop-v0` | PPO training environment |
| `PPO_TRAIN_TIMESTEPS` | `2_000_000` | PPO training steps (about 8 hours) |

## Results CSV

One row per episode. Dicts and lists are stored as JSON.

| Column | Meaning |
|---|---|
| `seed`, `reward`, `steps`, `wall_seconds` | The basics |
| `end_reason` | Why it ended: `diamond`, `budget used up in <stage>`, `controller failed in <stage>: <step>`, `no policy for <stage>`, `time limit` (includes MineRL's clock, which ends up to 100 steps early), `died` |
| `furthest_stage` | Furthest stage reached |
| `stage_entered_at` | Step at which each stage was first reached |
| `first_obtained` | Step at which each item first appeared |
| `log_gain_steps` | Step of every log gained (gaps show chopping speed) |
| `controller_failures` | Failed tries per scripted stage |
| `final_inventory` | Inventory at the end (empty after a death) |
| `gained` | Total of each item gained during the episode, counted as it arrives (kept after a death) |
| `stage_steps` | Steps spent in each stage, summed over all visits |
| `stage_gained` | Items gained in each stage, summed over all visits |
| `water` | `checks`: `[step, where, blueness, in water]` for every water check (looking straight down; 15 or more = water); `escapes`: `[start step, end step, result]` for every swim to dry ground (`land`, `gave up`, `episode ended`). Steps are episode steps (= video frames) |
| `table_place` | One entry per table placement in `craft_wood`: `[step, "front" / "below" / "failed", directions tried, taken back]` (taken back is true/false for a table in front, null otherwise) |
| `drop_in` | One entry per shuffle after a stall in `get_stone`: `[start step, end step, "in" or "not in"]`. "in" = new items came in (the agent dropped into its hole and picked up what had fallen there) |
| `descent` | One entry per dig to bedrock at the start of `find_diamond`: `[start step, end step, "bedrock" / "step limit" / "episode ended", items gained, shuffles in]`. Items gained is about the number of blocks dug (it includes the table and furnace left under the feet). "episode ended" = died (often lava) or mined a diamond on the way down; the reward tells which. Its shuffles are not in `drop_in` |

## Swapping Policies (BC, PPO, or Your Own)

Each learned stage has its own policy, chosen by a spec string. Policies can be swapped per stage without touching the controller or the episode loop.

| Spec | Policy |
|---|---|
| `bc:<path>.pth` | Behavioral cloning weights (`BCAgent` in `bc_agent.py`) |
| `ppo:<path>` | Stable-Baselines3 PPO model; give the path without `.zip` |
| `none` | No policy: the episode ends when it reaches this stage |

### For one run (command line)

```bash
# PPO chops, BC finds iron
python run_agent.py test --name ppo_chop --chop ppo:../standalone/potato

# Stock BC chops; the episode ends at find_iron
python run_agent.py test --name stock_bc --chop bc:../standalone/another_potato.pth --find-iron none

# A PPO model you just trained with train-ppo
python run_agent.py test --name potato_v2 --chop ppo:potato_v2
```

### As the new default (config)

Edit `POLICIES` in `run_agent.py`:

```python
"POLICIES": {
    "chop": "ppo:../standalone/potato",
    "find_iron": "bc:models/iron_all.pth",
    "find_diamond": None,
},
```

### What any policy must match

| Requirement | Detail |
|---|---|
| Input | The 64x64x3 RGB image (`uint8`, height x width x channels), nothing else |
| Output | An action index from 0 to 6, in `ActionShaping`'s order: 0 attack, 1 forward, 2 forward+jump, 3 camera up, 4 camera down, 5 camera right, 6 camera left (turns are 10 degrees) |
| Attack | Held for the policy in `ALWAYS_ATTACK_STAGES` (underground, not while looking more than 45 degrees up), the same as training with `always_attack=True` |
| Stage end | The loop hands over when the inventory shows the next stage; the policy never decides that |

PPO models from `run_agent.py train-ppo`, and `potato.zip` in `standalone/`, were trained with exactly this input and action set, so they work in any learned stage. `train-ppo` only trains chopping (`MineRLTreechop-v0`); a PPO policy for `find_iron` or `find_diamond` would need its own training environment.

### Adding a new kind of agent

1. Write a class with these methods:

    ```python
    class MyAgent:
        def __init__(self, path, env, device="cpu"):
            ...                           # load weights from path

        def reset(self):
            ...                           # called at the start of each visit to the stage

        def get_action(self, pov):
            ...                           # return an int from 0 to 6
    ```

2. Give it a prefix in `load_policy()` in `agents.py`, next to `bc:` and `ppo:`:

    ```python
    if kind == "my":
        from my_agent import MyAgent
        return MyAgent(path, env, device=device)
    ```

3. Use it like the others: `--chop my:path/to/weights`.

### Comparing policies fairly

Run each policy with the same `--episodes` and `--seed-start` (the same worlds), then compare:

```bash
python compare_results.py results/a.csv results/b.csv
```

Look at the `+/-` column before trusting a difference. With 30 episodes per run, even a 20-point gap in a stage's success rate can be chance; use 60 or more episodes for close comparisons.

## Notes

- **Wood budget.** Logs are only turned into planks when something needs them. Underground the agent cannot get more wood, so `CHOP_LOGS` (6) covers the wooden, stone and iron pickaxes, smelting fuel and a few replacement stone pickaxes.
- **BC caches.** Caches use per-frame labels (as `models/chop_all.pth` and `models/iron_all.pth` were trained) and also store each frame's raw camera and key actions (`raw_camera.npy`, `raw_keys.npy`) and the steps until the human's next log / iron ore / diamond (`steps_to_gain.npy`). Caches built before this change must be rebuilt.
- **Wolves.** Attack is held while chopping, so the agent sometimes hits a wolf and the pack kills it.
- **Seeds.** The same seed gives the same world, but BC policies sample their actions, so an episode does not repeat exactly.
- `str_to_act` reads camera values with `json.loads` (it used `eval()` in `standalone/`).
