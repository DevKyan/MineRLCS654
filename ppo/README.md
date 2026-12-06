# ppo/: PPO code snapshots (archival, not importable)

These are byte-for-byte snapshots kept for the record. They are not packages and are not on any
import path. Each one needs the modules of the tree it came from, so neither runs from here.
**The current harness lives in `staged_agent/`.** The find_iron macro PPO trainer (`train-ppo-iron`)
is in `train_ppo_iron_run_agent_v2.py` below.

## `train_ppo_iron_run_agent_v2.py` (the `train-ppo-iron` snapshot, PPO 200k)

A byte-identical copy of the v2 harness's `run_agent.py` (the frozen comparison arm
`staged_agent/compare/arm_v2/run_agent.py`, kept privately; md5 `20e3b0c5bb9a4ebb4a2f89fabde5b69f`,
sha256 `767f2f58115c508eb790598cfeb7ebd9d312c1d5491d118b34c1ed841ce7daf2`, 613 lines). It is the file
that holds `train-ppo-iron` (`def train_ppo_iron` line 231, subcommand registered at line 521), which
trained `staged_agent/models/iron_ppo/iron_ppo/iron_ppo_final.zip` ("PPO 200k"; command and settings in
[docs/PROVENANCE.md](../docs/PROVENANCE.md)). The live `staged_agent/run_agent.py` does **not** contain
this command: it has only `test` and `train-ppo` (chop).

The modules `train-ppo-iron` uses are in `staged_agent/`: `iron_env.py` (`FindIronMacroEnv`),
`reward.py` (`MinedBlockReward`), `iron_policy.py` (`IronPPO`, `FlatDictExtractor`, `MacroStatsCallback`,
`load_bc_encoder`) and `macros.py`. These four are byte-identical to the v2 harness's copies.

**For reading.** The file expects the v2 harness layout: it imports `start_envs`, `agents`, `evaluation`
and `env_components` from its own folder, and `iron_env.py` imports `controllers`, `evaluation`,
`env_components` and `start_envs`. In `staged_agent/` (v3) those modules differ from v2 (only `stages.py`
and `bc_agent.py` are the same), and the v2 harness is kept privately, so the command does not run from
this repository as is.

## `staged_agent_ppo_attempt/`

Source: `origin/ppo_attempt`, commit 7790cab (`SOURCE.txt`). This is the harness behind the
original full210 baseline (K1 controller).

| file | what it holds |
|---|---|
| `run_agent.py` | `train-ppo`: **fine-tunes** an existing PPO model (`PPO.load` of `PPO_BASE_MODEL ppo_diamond_wood_stable_50k.zip`) on `MineRLObtainDiamond-v0` with the `WoodProgressReward` wrapper (`staged_agent/wood_progress_env.py`, kept privately): lr 3e-6, ent 0.01, target KL 0.03, 4,000-step episodes, checkpoints every 25k steps to `checkpoints/<model-name>/`, final save as `<model-name>` |
| `evaluation.py` | chop-stall wander (`CHOP_STALL_STEPS`, `_make_wander`) and the `CHOP_LOGS_RELAX` schedule |
| `controllers.py` | `get_stone` with stall recovery: `nudge_in()` (step toward each side to drop into the hole), then `relocate()` |

Weights produced, according to the code: `<model-name>.zip` and checkpoints for whatever
`--model-name` was given. Which run and checkpoint became `staged_agent/models/ppo_diamond_wood.zip`
is **unknown** (the code doesn't say; see [docs/PROVENANCE.md](../docs/PROVENANCE.md)). The model is not in this repository (sha256 prefix `977f1445` in [docs/PROVENANCE.md](../docs/PROVENANCE.md)).

## `standalone_finetune/`

Source: the uncommitted working copy of `~/minerl-diamond-project/standalone/` (`SOURCE.txt`).
These are early Treechop PPO experiments on the standalone (single-handoff) agent.

| file | what it holds | weights produced, according to the code |
|---|---|---|
| `run_agent.py` | `fine_tune()`: `PPO.load("potato.zip")`, lr 1e-5, 10,000 steps on `TRAIN_ENV`; also `train()` (50,000 steps from scratch); `main()` runs `test()` only | `fine_tune()` saves `ppo_treechop_finetune_10k_lr1e5.zip`; `train()` saves `TRAIN_MODEL_NAME` = `ppo_treechop_finetune_10k_lr1e5` too |
| `run_agent_before_finetune.py` | the same file before `fine_tune()` was added: `train()` 50,000 steps | `ppo_treechop_50k.zip` (`TRAIN_MODEL_NAME`) |
| `controllers.py` | standalone controller with `retrieve_crafting_table()` and `mine_stone(max_steps=900)` | none |
| `evaluation.py` | a `wait(20)` before `mine_stone()` | none |

Other weights in that folder: `ppo_treechop_finetune_100k.zip` and `ppo_treechop_smoke_5000.zip`
were produced by **unknown** code (no snapshot names them). `bc_all_s0.pth` is loaded
(`BC_MODEL_NAME`), not produced, by this code; its producer is **unknown**. All five are external files, not in this repository
([docs/PROVENANCE.md](../docs/PROVENANCE.md) describes only the weights the reported runs use).
