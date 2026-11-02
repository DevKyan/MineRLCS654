from stable_baselines3 import PPO
from bc_agent import BCAgent

class PPOAgent:
    """
    Adapter around the Stable-Baselines3 PPO model.

    The evaluation loop only needs to call reset() and get_action().
    """

    def __init__(self, model_path, env, device="cpu"):
        self.model = PPO.load(
            model_path,
            verbose=1,
            device=device,
        )

        self.model.set_env(env)

    def reset(self):
        """
        Reset policy state at the beginning of an episode.

        The current PPO policy does not maintain an explicit recurrent
        hidden state, so there is nothing to reset yet.
        """
        pass

    def get_action(self, observation):
        """
        Convert an observation into a MineRL action index.
        """
        action, _ = self.model.predict(observation.copy())
        return action


def create_agent(env, config):
    """
    Construct the selected learned agent.
    """

    agent_type = config["AGENT_TYPE"].lower()

    if agent_type == "ppo":
        return PPOAgent(
            model_path=config["TEST_MODEL_NAME"],
            env=env,
            device=config["DEVICE"],
        )

    if agent_type == "bc":
        return BCAgent(
            model_path=config["BC_MODEL_NAME"],
            action_space=env.action_space,
            device=config["DEVICE"],
        )

    raise ValueError(
        f"Unknown agent type: {config['AGENT_TYPE']}"
    )