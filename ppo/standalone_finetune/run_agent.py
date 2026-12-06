"""
Reinforcement Learning agent that trains on MineRLTreechop environment. It is then evaluated on MineRLObtainDiamond by
running it for a certain number of ticks and then switching to the scripted part that crafts a wooden_pickaxe and digs
down to get some cobblestone.
With default parameters it trains in about 8 hours on a machine with a GeForce RTX 2080 Ti GPU.
It uses less than 8GB RAM and achieves an average reward of 8.3.
"""

import time
import gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from torch.utils.tensorboard import SummaryWriter
import minerl  # it's important to import minerl after SB3, otherwise model.save doesn't work...


from env_components import (
    PovOnlyObservation,
    ActionShaping,
    str_to_act,
    inventory_snapshot,
    equipped_item_snapshot,
)

from controllers import ScriptController
from agents import create_agent
from evaluation import (
    make_evaluation_env,
    run_policy_phase,
)
from evaluation import (
    make_evaluation_env,
    run_policy_phase,
    run_controller_phase,
)

# If you want to try out wandb integration, scroll to the bottom an uncomment line regarding `track_exp`
try:
    wandb = None
    import wandb
except ImportError:
    pass


config = {
    "TRAIN_TIMESTEPS": 50_000,
    "TRAIN_ENV": "MineRLTreechop-v0",
    "TRAIN_MODEL_NAME": "ppo_treechop_finetune_10k_lr1e5",
    "TEST_MODEL_NAME": "potato",
    "BC_MODEL_NAME": "bc_all_s0.pth",
    "TEST_EPISODES": 20,
    "MAX_TEST_EPISODE_LEN": 18_000,
    "TREECHOP_STEPS": 4000,
    "RECORD_TRAINING_VIDEOS": False,
    "RECORD_TEST_VIDEOS": False,
    "MIN_LOGS_FOR_HANDOFF": 3, # I found 3 to work a little better,but most likely going to increase to 4-5
    "ADAPTIVE_HANDOFF": True, # not used yet
    "AGENT_TYPE": "ppo", # ppo or bc
    "DEVICE": "cuda",
    "RENDER": False,
}

experiment_name = f"ppo_{int(time.time())}"


def make_env(idx):
    def thunk():
        env = gym.make(config["TRAIN_ENV"])
        if idx == 0 and config["RECORD_TRAINING_VIDEOS"]:
            env = gym.wrappers.Monitor(env, f"train_videos/{experiment_name}")
        env = PovOnlyObservation(env)
        env = ActionShaping(env, always_attack=True)
        env = gym.wrappers.RecordEpisodeStatistics(env)  # record stats such as returns
        return env
    return thunk


def track_exp(project_name=None):
    wandb.init(
        anonymous="allow",
        project=project_name,
        config=config,
        sync_tensorboard=True,
        name=experiment_name,
        monitor_gym=True,
        save_code=True,
    )

def train():
    env = DummyVecEnv([make_env(i) for i in range(1)])
    # For all the PPO hyperparameters you could tune see this:
    # https://github.com/DLR-RM/stable-baselines3/blob/6f822b9ed7d6e8f57e5a58059923a5b24e8db283/stable_baselines3/ppo/ppo.py#L16
    model = PPO('CnnPolicy', env, verbose=1, tensorboard_log=f"runs/{experiment_name}",device=config["DEVICE"],)
    model.learn(total_timesteps=config["TRAIN_TIMESTEPS"])  # 2m steps is about 8h at 70 FPS
    model.save(config["TRAIN_MODEL_NAME"])

    # MineRL might throw an exception when closing on Windows, but it can be ignored (the environment does close).
    try:
        env.close()
    except Exception:
        pass

def fine_tune():
    env = DummyVecEnv([make_env(0)])

    model = PPO.load(
        "potato.zip",
        env=env,
        device=config["DEVICE"],
    )

    # Lower learning rate for safer fine-tuning.
    fine_tune_lr = 1e-5
    model.lr_schedule = lambda _: fine_tune_lr

    for param_group in model.policy.optimizer.param_groups:
        param_group["lr"] = fine_tune_lr

    model.set_env(env)
    model._last_obs = None

    print("Loaded potato.zip for fine-tuning")
    print(f"Fine-tuning learning rate: {fine_tune_lr}")
    print("Fine-tuning environment:", config["TRAIN_ENV"])


    model.learn(
        total_timesteps=10_000,
        reset_num_timesteps=False,
    )

    model.save("ppo_treechop_finetune_10k_lr1e5")
    print("Saved ppo_treechop_finetune_10k_lr1e5.zip")

    try:
        env.close()
    except Exception:
        pass

def test():
    writer = SummaryWriter(f"runs/{experiment_name}")

    env, controller_env, raw_obs_wrapper = make_evaluation_env(
        config,
        experiment_name,
    )

    agent = create_agent(
        env,
        config,
    )

    for episode in range(config["TEST_EPISODES"]):
        episode_start_time = time.perf_counter()
        done = False
        total_reward = 0
        steps = 0
        rl_reward = 0.0
        script_reward = 0.0
        handoff_inventory = {}

        # Learned-policy phase and handoff.
        ppo_start_time = time.perf_counter()

        policy_result = run_policy_phase(
            env=env,
            base_env=controller_env,
            agent=agent,
            raw_obs_wrapper=raw_obs_wrapper,
            config=config,
        )

        obs = policy_result["observation"]
        done = policy_result["done"]
        steps = policy_result["steps"]
        rl_reward = policy_result["reward"]
        handoff_reason = policy_result["handoff_reason"]
        handoff_inventory = policy_result["inventory"]

        total_reward += rl_reward

        print(
            f"Episode #{episode + 1} RL-to-script handoff "
            f"at step {steps}: {handoff_reason}"
        )
        print(f"  Policy reward: {rl_reward}")
        print(f"  Inventory: {handoff_inventory}")

        ppo_elapsed = time.perf_counter() - ppo_start_time

 # Inventory-aware scripted controller.
        controller_result = run_controller_phase(
            controller_env=controller_env,
            raw_obs_wrapper=raw_obs_wrapper,
            handoff_inventory=handoff_inventory,
            done=done,
            config=config,
        )

        done = controller_result["done"]
        script_reward = controller_result["reward"]
        controller_steps = controller_result["steps"]
        controller_inventory = controller_result["inventory"]
        pickaxe_success = controller_result["pickaxe_success"]
        controller_elapsed = controller_result["elapsed"]

        total_reward += script_reward
        steps += controller_steps

        print(
            "  Controller result:",
            f"wooden_pickaxe={pickaxe_success}, "
            f"inventory={controller_inventory}",
        )

        episode_elapsed = time.perf_counter() - episode_start_time
        print(f"  policy/settling wall time: {ppo_elapsed:.2f} seconds")
        print(
            f"  Controller wall time: "
            f"{controller_elapsed:.2f} seconds"
        )
        print(f"  Total wall time: {episode_elapsed:.2f} seconds")
        if episode_elapsed > 0:
            print(
                f"  Wall-clock steps/sec: "
                f"{steps / episode_elapsed:.2f}"
            )

        print(
            "Raw observation keys:",
            list(raw_obs_wrapper.last_raw_observation.keys())
        )

        final_inventory = inventory_snapshot(
            raw_obs_wrapper.last_raw_observation
        )

        print(
            f"Episode #{episode + 1} summary:\n"
            f"  Policy reward: {rl_reward}\n"
            f"  Script reward: {script_reward}\n"
            f"  Total reward: {total_reward}\n"
            f"  Episode length: {steps}\n"
            f"  Wall time: {episode_elapsed:.2f} seconds\n"
            f"  Final inventory: {final_inventory}"
        )

        writer.add_scalar("return", total_reward, global_step=episode)

    env.close()


def main():
    # uncomment the following to upload the logs and videos to Weights and Biases
    # track_exp(project_name="minerl")
    #train()
    test()
    #fine_tune()

if __name__ == '__main__':
    main()
