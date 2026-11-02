import gym


class PovOnlyObservation(gym.ObservationWrapper):
    """
    Exposes only the POV image to the PPO policy while retaining
    the complete raw observation for the controller and logging.
    """

    def __init__(self, env):
        self.last_raw_observation = None
        super().__init__(env)
        self.observation_space = self.env.observation_space["pov"]

    def observation(self, observation):
        self.last_raw_observation = observation
        return observation["pov"]


class ActionShaping(gym.ActionWrapper):
    """
    Converts MineRL's large dictionary action space into a small
    discrete action space for PPO.
    """

    def __init__(self, env, camera_angle=10, always_attack=False):
        super().__init__(env)

        self.camera_angle = camera_angle
        self.always_attack = always_attack

        self._actions = [
            [("attack", 1)],
            [("forward", 1)],
            [("forward", 1), ("jump", 1)],
            [("camera", [-self.camera_angle, 0])],
            [("camera", [self.camera_angle, 0])],
            [("camera", [0, self.camera_angle])],
            [("camera", [0, -self.camera_angle])],
        ]

        self.actions = []

        for action_definition in self._actions:
            action = self.env.action_space.noop()

            for key, value in action_definition:
                action[key] = value

            if self.always_attack:
                action["attack"] = 1

            self.actions.append(action)

        self.action_space = gym.spaces.Discrete(len(self.actions))

    def action(self, action_index):
        return self.actions[action_index]


def str_to_act(env, actions):
    """
    Convert a readable action string into a MineRL dictionary action.

    Examples:
        "attack"
        "craft:planks"
        "camera:[10,0]"
        "attack forward"
        ""
    """

    action = env.action_space.noop()

    for command in actions.split():
        if ":" in command:
            key, value = command.split(":", 1)

            if key == "camera":
                action[key] = eval(value)
            else:
                action[key] = value
        else:
            action[command] = 1

    return action


def inventory_snapshot(raw_observation):
    """
    Return only nonzero inventory values as normal Python integers.
    """

    if raw_observation is None:
        return {}

    inventory = raw_observation.get("inventory", {})

    return {
        item: int(count)
        for item, count in inventory.items()
        if int(count) > 0
    }


def equipped_item_snapshot(raw_observation):
    """
    Return the item currently held in the main hand.
    """

    if raw_observation is None:
        return "unknown"

    equipped_items = raw_observation.get("equipped_items", {})
    mainhand = equipped_items.get("mainhand", {})

    return mainhand.get("type", "unknown")