"""
Reward for the find_iron stage, shared by the PPO macro agent and DQfD.

MinedBlockReward wraps a MineRL environment with dict observations (it reads
observation["inventory"]) and replaces the environment's reward with:

    + weight[item] for each item gained this step (only increases count, so
      crafting, smelting or a death never cost reward)
    + success_bonus once, when iron (ore + ingots) reaches success_iron;
      the episode then ends if terminate_on_success
    + step_penalty on every step
    + death_penalty when the episode ends early (not a time limit, not a success),
      or the inventory is suddenly emptied (a death with respawn)

Default weights (per item gained):

    iron_ore 10    coal 0.5    cobblestone 0.1    stone 0.1    dirt 0.02
    step -0.001    death -5    3 iron +10

Written like WoodProgressReward (staged_agent/wood_progress_env.py). The terms of
each step are in info["reward_terms"], the items gained in info["mined"].

Use start_active=False when something else (the scripted controller) plays the
first part of the episode: the wrapper then returns reward 0 and leaves `done`
alone until activate(observation) is called at the handoff.
"""

import gym
import numpy as np

DEFAULT_WEIGHTS = {
    "iron_ore": 10.0,
    "coal": 0.5,
    "cobblestone": 0.1,
    "stone": 0.1,
    "dirt": 0.02,
}


def inventory_counts(observation):
    """
    {item: int} from a MineRL observation (values may be numpy scalars or arrays).
    """

    inventory = observation.get("inventory", {}) if observation is not None else {}
    return {item: int(np.asarray(value).reshape(-1)[0]) for item, value in inventory.items()}


def iron_count(inventory):
    return inventory.get("iron_ore", 0) + inventory.get("iron_ingot", 0)


def gains(previous, current):
    """
    {item: amount} for every item whose count went up.
    """

    return {
        item: count - previous.get(item, 0)
        for item, count in current.items()
        if count > previous.get(item, 0)
    }


def inventory_wiped(previous, current):
    """
    True when a stocked inventory is suddenly empty: a death where the game respawns
    the player instead of ending the episode.
    """

    return sum(previous.values()) >= 3 and sum(current.values()) == 0


class MinedBlockReward(gym.Wrapper):
    def __init__(self, env, weights=None, success_iron=3, success_bonus=10.0,
                 terminate_on_success=True, step_penalty=0.001, death_penalty=5.0,
                 start_active=True):
        super().__init__(env)
        self.weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
        self.success_iron = success_iron
        self.success_bonus = success_bonus
        self.terminate_on_success = terminate_on_success
        self.step_penalty = step_penalty
        self.death_penalty = death_penalty
        self.start_active = start_active

        self.active = start_active
        self.previous = {}
        self.succeeded = False
        self.mined_total = {}

    def activate(self, observation):
        """
        Start rewarding from this observation on (its inventory is the baseline).
        """

        self.active = True
        self.previous = inventory_counts(observation)
        self.succeeded = iron_count(self.previous) >= self.success_iron
        self.mined_total = {}

    def pause(self):
        """
        Stop rewarding (reward 0, `done` passed through) while something else, such as
        the scripted controller re-crafting a pickaxe, acts in the middle of an episode.
        """

        self.active = False

    def resume(self, observation):
        """
        Start rewarding again after pause(), from this observation's inventory (so items
        gained or used while paused earn nothing), keeping the episode's totals and its
        3-iron success state.
        """

        self.active = True
        self.previous = inventory_counts(observation)

    def reset(self, **kwargs):
        observation = self.env.reset(**kwargs)
        self.active = False

        if self.start_active:
            self.activate(observation)

        return observation

    def step(self, action):
        observation, _, done, info = self.env.step(action)
        info = dict(info or {})

        if not self.active:
            return observation, 0.0, done, info

        current = inventory_counts(observation)
        mined = gains(self.previous, current)

        terms = {"mined": 0.0, "success": 0.0, "step": -self.step_penalty, "death": 0.0}

        for item, amount in mined.items():
            terms["mined"] += self.weights.get(item, 0.0) * amount
            self.mined_total[item] = self.mined_total.get(item, 0) + amount

        if not self.succeeded and iron_count(current) >= self.success_iron:
            self.succeeded = True
            terms["success"] = self.success_bonus

            if self.terminate_on_success:
                done = True

        truncated = info.get("TimeLimit.truncated", False)
        died_at_end = done and not truncated and not self.succeeded
        if died_at_end or inventory_wiped(self.previous, current):
            terms["death"] = -self.death_penalty
            info["died"] = True

        self.previous = current

        info["mined"] = mined
        info["reward_terms"] = terms
        info["iron_success"] = self.succeeded

        return observation, float(sum(terms.values())), done, info
