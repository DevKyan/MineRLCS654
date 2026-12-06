# MineRL Hybrid Agent: Learned Policy + Scripted Controller

A hybrid Minecraft agent built on [MineRL](https://minerl.io/). A learned policy (PPO or behavioral cloning) chops trees from raw pixels. Once enough logs are collected, an inventory-aware scripted controller takes over to craft a wooden pickaxe and mine cobblestone.

The agent is trained on `MineRLTreechop-v0` and evaluated on `MineRLObtainDiamond-v0`.

## How It Works

Each evaluation episode has two phases:

1. **Policy phase.** The learned agent sees only the POV image and picks from 7 discrete actions (attack, forward, forward+jump, 4 camera moves). Attack is held on at all times. The phase ends when the agent holds at least `MIN_LOGS_FOR_HANDOFF` logs for 5 consecutive steps, when `TREECHOP_STEPS` is reached, or when the environment ends.
2. **Controller phase.** If the handoff inventory has enough logs, `ScriptController` crafts planks, sticks, and a crafting table, places the table, crafts and equips a wooden pickaxe, then mines downward until it has 12 cobblestone (or 600 steps pass). It checks the inventory after each stage rather than assuming success.

## Project Structure

| File | Purpose |
|---|---|
| `run_agent.py` | Entry point. Contains `train()` and `test()`; `main()` currently runs `test()` only. |
| `agents.py` | `PPOAgent` wrapper and the `create_agent()` factory (`ppo` or `bc`). |
| `bc_agent.py` | `NatureCNN` and `BCAgent` for the behavioral cloning baseline. |
| `env_components.py` | Gym wrappers (`PovOnlyObservation`, `ActionShaping`) and helpers (`str_to_act`, `inventory_snapshot`, `equipped_item_snapshot`). |
| `controllers.py` | `ScriptController`: crafting, equipping, and stone mining logic. |
| `evaluation.py` | Evaluation env construction, `run_policy_phase()`, `run_controller_phase()`. |
| `potato.zip` | Trained Stable-Baselines3 PPO model (`TEST_MODEL_NAME = "potato"`). |
| `another_potato.pth` | Trained BC network weights (`BC_MODEL_NAME`). |

## Usage

### Evaluate

```bash
python run_agent.py
```

Runs `TEST_EPISODES` episodes and prints a per-episode summary: policy reward, script reward, total reward, episode length, wall time, and final inventory. Returns are logged to TensorBoard.

```bash
tensorboard --logdir runs
```

### Train

Open `run_agent.py` and edit `main()`:

```python
def main():
    # track_exp(project_name="minerl")   # optional: W&B logging
    train()
    # test()
```

Training uses PPO with a `CnnPolicy` on one environment. At the default 2M timesteps it takes roughly 8 hours on a GeForce RTX 2080 Ti-class GPU. The model is saved to `TRAIN_MODEL_NAME`.

### Switch Between PPO and BC

Set `AGENT_TYPE` in `run_agent.py`:

```python
"AGENT_TYPE": "ppo",   # or "bc"
```

## Configuration

All settings live in `run_agent.py`.

| Key | Default | Description |
|---|---|---|
| `TRAIN_TIMESTEPS` | `2_000_000` | PPO training steps |
| `TRAIN_ENV` | `MineRLTreechop-v0` | Training environment |
| `TRAIN_MODEL_NAME` | `potato` | Output name for the trained PPO model |
| `TEST_MODEL_NAME` | `potato` | PPO model loaded at evaluation |
| `BC_MODEL_NAME` | `another_potato.pth` | BC weights loaded when `AGENT_TYPE = "bc"` |
| `TEST_EPISODES` | `20` | Number of evaluation episodes |
| `MAX_TEST_EPISODE_LEN` | `18_000` | Upper bound on episode length |
| `TREECHOP_STEPS` | `4_000` | Max steps for the policy phase |
| `MIN_LOGS_FOR_HANDOFF` | `3` | Logs needed to hand off to the controller |
| `ADAPTIVE_HANDOFF` | `True` | Defined in config but not currently read by the code |
| `AGENT_TYPE` | `ppo` | `ppo` or `bc` |
| `DEVICE` | `cpu` | `cpu` or `cuda` |
| `RECORD_TRAINING_VIDEOS` | `False` | Save training videos to `train_videos/` |
| `RECORD_TEST_VIDEOS` | `False` | Save test videos to `test_videos/` |

The episode time limit is `min(MAX_TEST_EPISODE_LEN, TREECHOP_STEPS + 1200)`, where 1200 is the controller's step budget.

## Adding a New Agent

The evaluation loop is policy-agnostic. Any agent needs two methods:

```python
class MyAgent:
    def reset(self): ...
    def get_action(self, observation): ...   # returns a discrete action index
```

Then register it in `create_agent()` in `agents.py`.

## Notes

- `str_to_act` uses `eval()` to parse camera values. It is only fed hardcoded strings from `controllers.py`, but do not pass it untrusted input.
- The controller's crafting sequence is timing-sensitive and was adapted from the MineRL baseline; the wait and step counts matter.
