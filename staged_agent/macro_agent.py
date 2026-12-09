"""
The macro-PPO find_iron policy for evaluation ("macro:<zip>" or "macro:random"),
kept out of the team's agents.py. MacroAgent is copied unchanged from
staged_agent_v2/staged_agent/agents.py; create_policies is agents.create_policies
plus the "macro:" spec, and run_agent.py test uses it.

    "macro:random"                find_iron macros (macros.py), chosen uniformly at random
    "macro:models/iron_ppo/x.zip" find_iron macros chosen by a train-ppo-iron model

The team's evaluation.run_episode does not call start_episode(), so a model trained
with --depth-feature on would carry its depth proxy across episodes; such models
are refused here.
"""

import json
import os

import numpy as np

import agents


class MacroAgent:
    """
    Runs macros (macros.py) one primitive at a time, so evaluation.run_learned still
    checks the inventory after every step. A new macro is chosen whenever the last
    one has finished: uniformly at random (model_path "random") or by a
    train-ppo-iron model.

    policy_env is the ActionShaping wrapper (camera pitch); its .env is the
    PovOnlyObservation wrapper (inventory for the observation).

    With the environment variable MACRO_TRACE=<file>, one line per macro is appended
    to that file (for calibrating macros).
    """

    def __init__(self, model_path, policy_env, device="cpu", seed=0, model=None):
        import macros

        self.macros = macros
        self.spec = "macro:" + model_path
        self.policy_env = policy_env
        self.raw = policy_env.env
        self.executor = macros.MacroExecutor()
        self.rng = np.random.RandomState(seed)
        self.model = model

        if model is None and model_path.lower() != "random":
            from iron_policy import IronPPO

            self.model = IronPPO.load(
                model_path,
                device=device,
                custom_objects={
                    "learning_rate": 0.0,
                    "lr_schedule": lambda _: 0.0,
                    "clip_range": lambda _: 0.0,
                },
            )

        # Brightening is part of the trained model (saved by train-ppo-iron), so the
        # policy sees the same kind of frames as in training.
        self.brighten = None if self.model is None else bool(getattr(self.model, "brighten", False))

        # Depth proxy features (macros.DepthTracker), also part of the trained model.
        self.depth_feature = None if self.model is None else bool(getattr(self.model, "depth_feature", False))
        self.depth = macros.DepthTracker()

        self.trace_path = os.environ.get("MACRO_TRACE")
        self.prev_macro = None

    def describe(self):
        """
        Settings recorded with each evaluation episode.
        """

        settings = {"spec": self.spec, "brighten": self.brighten, "depth_feature": self.depth_feature}

        if self.model is not None:
            settings["init"] = getattr(self.model, "encoder_init", None)
            settings["encoder_file"] = getattr(self.model, "encoder_file", None)

        return settings

    def start_episode(self):
        """
        Called by evaluation.run_episode at the start of every episode: the depth
        proxy counts over the whole episode (all find_iron visits), as in training.
        """

        self.depth.reset()

    def reset(self):
        # A new find_iron visit: the macro in progress (if any) was cut short by the
        # stage change, so it does not count for the depth proxy.
        self.executor.cancel()
        self.executor.macro = None
        self.prev_macro = None
        self._trace_start = None

    def _inventory(self):
        from env_components import inventory_snapshot
        return inventory_snapshot(self.raw.last_raw_observation)

    def choose_macro(self, pov):
        if self.model is None:
            return int(self.rng.randint(self.macros.N_MACROS))

        obs = self.macros.build_observation(
            pov, self.policy_env.pitch, self.prev_macro, self._inventory(),
            brighten_pov=self.brighten,
            depth=self.depth.features() if self.depth_feature else None)
        action, _ = self.model.predict(self.macros.flatten_observation(obs))
        return int(action)

    def get_action(self, observation):
        primitive = self.executor.next(observation, self.policy_env.pitch)

        if primitive is None:
            if self.executor.macro is not None:
                self._trace_end()
                self.depth.on_macro_end(self.executor)
                self.prev_macro = self.executor.macro

            self.executor.start(self.choose_macro(observation), self.policy_env.pitch)
            self._trace_begin()
            primitive = self.executor.next(observation, self.policy_env.pitch)

        self.depth.on_primitive()
        return int(primitive)

    def _trace_begin(self):
        if self.trace_path:
            self._trace_start = (self.executor.chosen, self.policy_env.pitch, self._inventory())

    def _trace_end(self):
        if not (self.trace_path and getattr(self, "_trace_start", None)):
            return

        chosen, pitch, before = self._trace_start
        after = self._inventory()
        gained = {k: v - before.get(k, 0) for k, v in after.items() if v > before.get(k, 0)}

        with open(self.trace_path, "a") as f:
            f.write(json.dumps({
                "chosen": self.macros.MACRO_NAMES[chosen],
                "ran": self.macros.MACRO_NAMES[self.executor.macro],
                "steps": self.executor.steps,
                "hazard": self.executor.aborted,
                "start_pitch": pitch,
                "end_pitch": self.policy_env.pitch,
                "gained": gained,
            }) + "\n")


def load_policy(spec, env, device="cpu", bc_temperature=1.0):
    """
    agents.load_policy, plus "macro:<path|random>".
    """

    kind, _, path = (spec or "").partition(":")

    if kind.lower() != "macro":
        return agents.load_policy(spec, env, device, bc_temperature=bc_temperature)

    agent = MacroAgent(path, env, device=device)

    if agent.depth_feature:
        raise ValueError("{} uses the depth feature, which needs evaluation.run_episode to call "
                         "start_episode(); the team's evaluation.py does not".format(spec))

    return agent


def create_policies(env, config):
    """
    agents.create_policies, with load_policy above.
    """

    return {
        stage: load_policy(spec, env, config["DEVICE"],
                           bc_temperature=config.get("BC_TEMPERATURE", 1.0))
        for stage, spec in config["POLICIES"].items()
    }
