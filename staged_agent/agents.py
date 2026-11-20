"""
Learned policies, one per learned stage.

A policy is given as a short "spec" string:

    "bc:models/chop_all.pth"      behavioral cloning weights
    "ppo:../standalone/potato"    Stable-Baselines3 PPO model (potato.zip)
    None or "none"                no policy: the episode ends at this stage

Every agent has two methods:

    reset()
    get_action(pov)    returns the index of one of the 7 discrete actions
"""


class PPOAgent:
    """
    Adapter around a Stable-Baselines3 PPO model.
    """

    def __init__(self, model_path, env, device="cpu"):
        # Only needed when a PPO policy is used.
        from stable_baselines3 import PPO

        # The learning-rate and clip-range schedules are saved as Python functions,
        # which don't load across Python versions (potato.zip was saved under 3.7).
        # They are only used for training, so placeholders are safe here.
        self.model = PPO.load(
            model_path,
            device=device,
            custom_objects={
                "learning_rate": 0.0,
                "lr_schedule": lambda _: 0.0,
                "clip_range": lambda _: 0.0,
            },
        )

        self.model.set_env(env)

    def reset(self):
        """
        The PPO policy has no recurrent state, so there is nothing to reset.
        """

        pass

    def get_action(self, observation):
        """
        Convert a POV observation into a discrete action index.
        """

        action, _ = self.model.predict(observation.copy())
        return int(action)


def load_policy(spec, env, device="cpu", bc_temperature=1.0):
    """
    Build the agent described by a spec string, or return None for "none".
    bc_temperature applies to BC policies only.
    """

    if not spec or spec.lower() == "none":
        return None

    kind, _, path = spec.partition(":")
    kind = kind.lower()

    if kind == "bc":
        # Only needed when a BC policy is used.
        from bc_agent import BCAgent

        return BCAgent(
            path,
            env.action_space,
            device=device,
            temperature=bc_temperature,
        )

    if kind == "ppo":
        return PPOAgent(
            path,
            env,
            device=device,
        )

    raise ValueError(
        "Policy spec must look like 'bc:<path>' or 'ppo:<path>', got {!r}".format(spec)
    )


def create_policies(env, config):
    """
    Return {stage: agent or None} for every learned stage in config["POLICIES"].
    """

    policies = {}

    for stage, spec in config["POLICIES"].items():
        policies[stage] = load_policy(
            spec,
            env,
            config["DEVICE"],
            bc_temperature=config.get("BC_TEMPERATURE", 1.0),
        )

    return policies
