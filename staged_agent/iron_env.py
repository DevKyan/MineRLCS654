"""
Training environment for the find_iron macro policy (train-ppo-iron).

One reset = one MineRL episode on the find_iron start (start_envs.py): the scripted
controller plays get_stone and craft_stone exactly as in evaluation, readies the
pickaxe and levels the camera, and then the policy takes over. One step = one macro
(macros.py), run primitive by primitive through the same ActionShaping wrapper,
always_attack and ATTACK_UP_LIMIT as evaluation.

The reward is reward.MinedBlockReward (summed over the macro's primitives). An
episode ends when:
    - the inventory leaves find_iron for HANDOFF_CONFIRM_STEPS steps (3 iron is a
      success; a worn-out pickaxe or a death also leaves the stage),
    - MineRL ends the episode (death),
    - the policy has used `max_primitives` steps (time limit, info["TimeLimit.truncated"]).

With survive_pickaxe=True (A2), a worn-out pickaxe does not end the episode: as in
evaluation, the scripted controller re-crafts it (reward paused meanwhile) and a new
find_iron visit starts in the same episode; max_primitives counts policy steps only,
across visits.

Seeds count up from seed_start (keep them away from the evaluation seeds 0-49). If
the controller fails before find_iron, the next seed is tried.

The policy's POV is brightened (macros.brighten) unless brighten=False; the hazard
guard always sees the raw frame.

Observations are flat float32 vectors (macros.flatten_observation): SB3 1.0 has no
Dict observations. iron_policy.FlatDictExtractor splits them up again.
"""

import gym
import numpy as np

import macros
import stages
from controllers import ScriptController
from env_components import ActionShaping, PovOnlyObservation, inventory_snapshot
from evaluation import EpisodeStats
from reward import MinedBlockReward


class FindIronMacroEnv(gym.Env):
    metadata = {"render.modes": []}

    def __init__(self, config, base_env=None, seed_start=10_000, max_primitives=3000,
                 reward_kwargs=None, log=print, max_seed_tries=5, brighten=True,
                 depth_feature=False, survive_pickaxe=False):
        """
        base_env: a MineRL-like environment; by default the find_iron start env.
        """

        self.config = config
        self.seed_start = seed_start
        self.max_primitives = max_primitives
        self.log = log
        self.max_seed_tries = max_seed_tries
        self.brighten = brighten
        self.depth_feature = depth_feature
        self.survive_pickaxe = survive_pickaxe
        self.depth = macros.DepthTracker()        # used only with depth_feature

        if base_env is None:
            from start_envs import make_start_env
            base_env = make_start_env("find_iron")

        # Same stack as evaluation.wrap_env, with the reward under the stats.
        env = gym.wrappers.TimeLimit(base_env, config["MAX_EPISODE_LEN"])
        self.reward_env = MinedBlockReward(env, start_active=False, **(reward_kwargs or {}))
        self.stats = EpisodeStats(self.reward_env)
        self.raw = PovOnlyObservation(self.stats)
        self.policy_env = ActionShaping(self.raw, always_attack=True)

        self.action_space = gym.spaces.Discrete(macros.N_MACROS)
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(macros.flat_size(depth_feature),), dtype=np.float32,
        )

        self.executor = macros.MacroExecutor()
        self.next_seed = seed_start
        self.episodes = 0
        self.prev_macro = None
        self.primitives = 0
        self.seed_used = None
        self.handoff_step = 0
        self._in_new_stage = 0

    # ---------------------------------------------------------------- helpers

    def _inventory(self):
        return inventory_snapshot(self.raw.last_raw_observation)

    def _stage(self):
        return stages.current_stage(self._inventory(), self.config["CHOP_LOGS"])

    def _observation(self):
        obs = macros.build_observation(
            self.raw.last_raw_observation["pov"],
            self.policy_env.pitch,
            self.prev_macro,
            self._inventory(),
            brighten_pov=self.brighten,
            depth=self.depth.features() if self.depth_feature else None,
        )
        return macros.flatten_observation(obs)

    def _controller_to_find_iron(self):
        """
        Let this episode's controller play the scripted stages until find_iron, exactly
        as evaluation.run_episode does (same controller for the whole episode, same
        failure count per stage, MAX_CONTROLLER_FAILS). Returns None when find_iron is
        reached (pickaxe in hand, camera level), otherwise why not.
        """

        controller = self._controller

        while True:
            stage = self._stage()

            if stage == stages.FIND_IRON:
                controller.prepare_learned(stage)
                return "env_done" if controller.done else None

            if stage in stages.LEARNED:
                return "left stage: " + stage       # chop or later: not what this env trains

            finished = controller.run(stage)

            if controller.done:
                return "env_done"

            if not finished or self._stage() == stage:
                failures = self._controller_failures
                failures[stage] = failures.get(stage, 0) + 1
                if failures[stage] >= self.config["MAX_CONTROLLER_FAILS"]:
                    return "controller failed in {}: {}".format(stage, controller.last_failure)

    def _play_to_find_iron(self, seed):
        """
        Reset on `seed` and let the controller play until find_iron. Returns True if
        find_iron was reached.
        """

        self.policy_env.seed(seed)
        self.policy_env.reset()
        self._controller = ScriptController(self.raw, self.raw, log=lambda *a: None)
        self._controller_failures = {}

        why = self._controller_to_find_iron()
        if why is not None and why.startswith("controller failed"):
            self.log("  seed {}: {}".format(seed, why))
        return why is None

    def _start_visit(self):
        """
        Hand a find_iron visit to the policy (as evaluation.run_learned does): held
        attack with the up limit, camera level, no macro in progress.
        """

        self.policy_env.always_attack = True
        self.policy_env.up_limit = self.config.get("ATTACK_UP_LIMIT", {}).get(stages.FIND_IRON)
        self.policy_env.pitch = 0.0           # prepare_learned leveled the camera
        self.prev_macro = None
        self._in_new_stage = 0

    def _recraft(self):
        """
        --survive-pickaxe: the pickaxe wore out (the stage went back to a scripted one).
        As in evaluation, the controller re-crafts it and a new find_iron visit starts in
        the same episode. The reward is paused meanwhile, so the controller's mining and
        crafting earn nothing. Returns None if the policy can continue, else why not.
        """

        stage = self._stage()
        steps_before, gained_before = self.stats.steps, dict(self.stats.gained)
        self.reward_env.pause()
        why = self._controller_to_find_iron()

        gained = {k: v - gained_before.get(k, 0) for k, v in self.stats.gained.items()
                  if v > gained_before.get(k, 0)}
        self.log("  re-craft (episode {}, seed {}): pickaxe worn out at policy step {} -> {}; "
                 "controller {} steps, gained {} (not rewarded); {}".format(
                     self.episodes, self.seed_used, self.primitives, stage,
                     self.stats.steps - steps_before, gained, why or "back in find_iron"))
        if why is not None:
            return why
        self.recrafts += 1
        self._start_visit()
        self.reward_env.resume(self.raw.last_raw_observation)
        return None

    # ---------------------------------------------------------------- gym API

    def seed(self, seed=None):
        if seed is not None:
            self.next_seed = seed
        return [self.next_seed]

    def reset(self):
        for _ in range(self.max_seed_tries):
            seed = self.next_seed
            self.next_seed += 1

            if self._play_to_find_iron(seed):
                break
        else:
            raise RuntimeError("find_iron not reached in {} seeds (last {})".format(
                self.max_seed_tries, seed))

        self.seed_used = seed
        self.episodes += 1
        self._start_visit()
        self.reward_env.activate(self.raw.last_raw_observation)
        self.primitives = 0
        self.recrafts = 0
        self.depth.reset()                    # per episode (it carries over re-craft visits)
        self.handoff_step = self.stats.steps
        self._return = 0.0
        self._macro_counts = np.zeros(macros.N_MACROS, dtype=np.int64)
        self._aborts = {}

        return self._observation()

    def step(self, macro):
        macro = int(macro)
        self.executor.start(macro, self.policy_env.pitch)

        total = 0.0
        done = False
        info = {}
        end = None
        recraft = False

        while True:
            primitive = self.executor.next(
                self.raw.last_raw_observation["pov"], self.policy_env.pitch)

            if primitive is None:
                break

            _, reward, done, step_info = self.policy_env.step(primitive)
            self.primitives += 1
            self.depth.on_primitive()
            total += reward

            if step_info.get("died"):
                end = "died"
                done = True
                break

            if done:
                if end is None:
                    end = "success" if step_info.get("iron_success") else "env_done"
                break

            if self._stage() != stages.FIND_IRON:
                self._in_new_stage += 1
            else:
                self._in_new_stage = 0

            if self._in_new_stage >= self.config["HANDOFF_CONFIRM_STEPS"]:
                if self.reward_env.succeeded:
                    done, end = True, "success"
                elif self.survive_pickaxe and self._stage() not in stages.LEARNED:
                    recraft = True                  # handled after this macro is closed
                else:
                    done, end = True, "left stage: " + self._stage()
                break

            if self.primitives >= self.max_primitives:
                done = True
                end = "time limit"
                info["TimeLimit.truncated"] = True
                break

        self.depth.on_macro_end(self.executor)    # before cancel: counts only completed macros
        self.executor.cancel()
        self.prev_macro = self.executor.macro
        self._macro_counts[self.executor.macro] += 1
        if self.executor.aborted:
            self._aborts[self.executor.aborted] = self._aborts.get(self.executor.aborted, 0) + 1
        self._return += total

        if recraft:
            stage_before = self._stage()
            why = self._recraft()
            info["recraft"] = {"from_stage": stage_before, "ok": why is None}
            if why is not None:
                done, end = True, "re-craft failed ({}): {}".format(stage_before, why)

        info.update(
            macro=self.executor.macro,
            chosen_macro=macro,
            hazard=self.executor.aborted,
            primitives=self.executor.steps,
        )

        if done:
            info["episode_summary"] = self._summary(end)

        return self._observation(), float(total), bool(done), info

    def _summary(self, end):
        mined = self.reward_env.mined_total
        blocks = sum(mined.get(item, 0) for item in
                     ("cobblestone", "stone", "dirt", "coal", "iron_ore"))
        return {
            "episode": self.episodes,
            "seed": self.seed_used,
            "primitives": self.primitives,
            "return": round(self._return, 3),
            "end": end,
            "blocks": blocks,
            "iron_ore": mined.get("iron_ore", 0),
            "coal": mined.get("coal", 0),
            "macro_counts": {name: int(n) for name, n in zip(macros.MACRO_NAMES, self._macro_counts)},
            "hazard_aborts": dict(self._aborts),
            "brighten": self.brighten,
            "depth_feature": self.depth_feature,
            "survive_pickaxe": self.survive_pickaxe,
            "recrafts": self.recrafts,
        }

    def close(self):
        try:
            self.policy_env.close()
        except Exception:
            pass
