import gym
import time

from env_components import (
    PovOnlyObservation,
    ActionShaping,
    inventory_snapshot,
    str_to_act,
)
from controllers import ScriptController

def make_evaluation_env(config, experiment_name):
    """
    Build the evaluation environment and return:

        env:
            Discrete-action environment used by the learned agent.

        controller_env:
            Full-action environment used by the scripted controller.

        raw_obs_wrapper:
            Wrapper that stores the complete raw observation.
    """

    controller_budget = 1200

    base_env = gym.make("MineRLObtainDiamond-v0").env

    time_limit = min(
        config["MAX_TEST_EPISODE_LEN"],
        config["TREECHOP_STEPS"] + controller_budget,
    )

    base_env = gym.wrappers.TimeLimit(
        base_env,
        time_limit,
    )

    if config["RECORD_TEST_VIDEOS"]:
        base_env = gym.wrappers.Monitor(
            base_env,
            f"test_videos/{experiment_name}",
            force=True,
        )

    raw_obs_wrapper = PovOnlyObservation(base_env)

    env = ActionShaping(
        raw_obs_wrapper,
        always_attack=True,
    )

    controller_env = raw_obs_wrapper

    return env, controller_env, raw_obs_wrapper


def run_policy_phase(
    env,
    base_env,
    agent,
    raw_obs_wrapper,
    config,
):
    """
    Run the learned policy until it reaches the handoff condition,
    the environment ends, or the PPO step limit is reached.

    This is intentionally policy-agnostic so PPO and BC can both use it.
    """

    obs = env.reset()
    agent.reset()
    done = False
    steps = 0
    policy_reward = 0.0
    log_ready_steps = 0

    max_policy_steps = config["TREECHOP_STEPS"]
    handoff_reason = "maximum policy steps reached"

    for _ in range(max_policy_steps):
        action = agent.get_action(obs)

        obs, reward, done, _ = env.step(action)
        if config.get("RENDER", False):
            env.render()

        policy_reward += float(reward)
        steps += 1

        inventory = inventory_snapshot(
            raw_obs_wrapper.last_raw_observation
        )

        if inventory.get("log", 0) >= config["MIN_LOGS_FOR_HANDOFF"]:
            log_ready_steps += 1
        else:
            log_ready_steps = 0

        if log_ready_steps >= 5:
            handoff_reason = "minimum log requirement reached"
            break

        if done:
            handoff_reason = "environment ended"
            break

    # Give the environment a short settling period before the controller.
    if not done:
        for _ in range(20):
            _, reward, done, _ = base_env.step(
                str_to_act(base_env, "")
            )

            policy_reward += float(reward)
            steps += 1

            if done:
                break

    handoff_inventory = inventory_snapshot(
        raw_obs_wrapper.last_raw_observation
    )

    return {
        "done": done,
        "steps": steps,
        "reward": policy_reward,
        "observation": obs,
        "handoff_reason": handoff_reason,
        "inventory": handoff_inventory,
    }

def run_controller_phase(
    controller_env,
    raw_obs_wrapper,
    handoff_inventory,
    done,
    config,
):
    """
    Run the inventory-aware controller after the learned-policy phase.
    """

    pickaxe_success = False
    controller_reward = 0.0
    controller_steps = 0
    controller_inventory = handoff_inventory
    controller_elapsed = 0.0

    has_enough_logs = (
        handoff_inventory.get(
            "log",
            0,
        )
        >= config["MIN_LOGS_FOR_HANDOFF"]
    )

    if not done and has_enough_logs:
        controller_start_time = time.perf_counter()

        controller = ScriptController(
            controller_env,
            raw_obs_wrapper,
        )

        pickaxe_success = controller.craft_wooden_pickaxe()

        if pickaxe_success and not controller.done:
            controller.wait(20)

            if not controller.done:
                controller.mine_stone()

        controller_reward = controller.script_reward
        controller_steps = controller.steps
        done = controller.done
        controller_inventory = controller.inventory()

        controller_elapsed = (
            time.perf_counter() - controller_start_time
        )
    else:
        print(
            "  Skipping controller: insufficient logs "
            "or environment already ended."
        )

    return {
        "done": done,
        "reward": controller_reward,
        "steps": controller_steps,
        "inventory": controller_inventory,
        "pickaxe_success": pickaxe_success,
        "elapsed": controller_elapsed,
    }