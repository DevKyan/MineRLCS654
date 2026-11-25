import copy
import json

import gym
import numpy as np

# Frame stacks use frames t, t-4, t-8, ... (must match STACK_SPACING in
# bc-training/baselines_2021/segments.py, used when training).
STACK_SPACING = 4


def stacked_frames(history, n_frames, spacing=STACK_SPACING):
    """
    Join the newest frame with the frames `spacing`, 2*spacing, ... steps earlier
    (newest first) on the color axis. Until enough history exists, the earliest
    frame is repeated, as in training.
    """

    newest = len(history) - 1
    picks = [history[max(newest - k * spacing, 0)] for k in range(n_frames)]
    return np.concatenate(picks, axis=-1)


class PovOnlyObservation(gym.ObservationWrapper):
    """
    Exposes only the POV image to the learned policy while retaining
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
    discrete action space for the learned policies.

    Each action exists in two versions: with and without attack held.
    always_attack picks which version is used, and can be switched
    between stages.

    With always_attack on, up_limit (degrees) stops attack being held
    while the camera points more than up_limit above level, because
    mining overhead drops sand and gravel on the agent. Choosing
    action 0 (attack) still attacks.

    pitch is the camera angle built from this wrapper's own turns
    (negative = up), capped at +/-90 like Minecraft. Reset it to 0
    whenever the camera has just been leveled.
    """

    def __init__(self, env, camera_angle=10, always_attack=False):
        super().__init__(env)

        self.camera_angle = camera_angle
        self.always_attack = always_attack
        self.up_limit = None
        self.pitch = 0.0

        self._actions = [
            [("attack", 1)],
            [("forward", 1)],
            [("forward", 1), ("jump", 1)],
            [("camera", [-self.camera_angle, 0])],
            [("camera", [self.camera_angle, 0])],
            [("camera", [0, self.camera_angle])],
            [("camera", [0, -self.camera_angle])],
        ]

        self._plain = []
        self._attacking = []

        for action_definition in self._actions:
            action = self.env.action_space.noop()

            for key, value in action_definition:
                action[key] = value

            self._plain.append(action)

            attacking = copy.copy(action)
            attacking["attack"] = 1
            self._attacking.append(attacking)

        self.action_space = gym.spaces.Discrete(len(self._plain))

    @property
    def actions(self):
        """
        The action set currently in use (with or without attack held).
        """

        if self.always_attack:
            return self._attacking

        return self._plain

    def action(self, action_index):
        """
        Turn a discrete action index into a MineRL action.

        Also keeps track of the camera pitch, so held attack can be
        switched off while looking steeply up.
        """

        chosen = self._plain[action_index]

        # Pitch moves with each up/down turn and is capped like Minecraft's.
        new_pitch = self.pitch + float(chosen["camera"][0])
        self.pitch = max(-90.0, min(90.0, new_pitch))

        looking_up = (
            self.up_limit is not None
            and self.pitch <= -self.up_limit
        )

        if self.always_attack and not looking_up:
            return self._attacking[action_index]

        return chosen


# Water, seen from the agent's own 64x64 view (pov, RGB).
#
# Looking straight down, water makes the whole view blue: mean blue minus the
# larger of mean red and mean green. Measured on looking-down frames from the
# digvid40 videos: water +38 to +46; grass, dirt, logs, leaves and the
# crafting table -13 to -49. A value of WATER_BLUENESS or more counts as water.
WATER_BLUENESS = 15

# Looking level, a pixel is "water blue" when its blue beats both red and
# green by this much. Over water 60-91% of the lower half of the view was
# water blue, over dry ground 0%.
WATER_PIXEL_MARGIN = 20


def blueness(pov):
    """
    Mean blue minus the larger of mean red and mean green, over the whole view.
    """

    mean = np.asarray(pov, dtype=np.float64).reshape(-1, 3).mean(axis=0)
    return float(mean[2] - max(mean[0], mean[1]))


def lower_blue_share(pov, margin=WATER_PIXEL_MARGIN):
    """
    Share of water-blue pixels in the lower half of the view. Looking level,
    the lower half shows the ground (or water) ahead, never the sky.
    """

    image = np.asarray(pov, dtype=np.int32)
    lower = image[image.shape[0] // 2:]
    blue = lower[..., 2] > np.maximum(lower[..., 0], lower[..., 1]) + margin
    return float(blue.mean())


# Sky, seen looking straight up. A pixel is sky when it is bright and at
# least as blue as it is red or green (blue sky, white clouds and sun). In
# the center of straight-up frames from the videos, canopy and logs had
# 0.00-0.04 of their pixels sky, partly open canopy 0.13-0.30, open sky 0.93.
# Open sky above = at least SKY_SHARE of the center is sky. At night the sky
# is dark, so it reads as a ceiling (clear_above then just uses its step cap).
SKY_SHARE = 0.5
SKY_MIN_BLUE = 140


def sky_share(pov):
    """
    Share of sky pixels in the central quarter of the view (what is straight
    ahead of the crosshair: straight above the head when looking up).
    """

    image = np.asarray(pov, dtype=np.int32)
    h, w = image.shape[0], image.shape[1]
    center = image[3 * h // 8:5 * h // 8, 3 * w // 8:5 * w // 8]
    r, g, b = center[..., 0], center[..., 1], center[..., 2]
    sky = (b >= r) & (b >= g) & (b > SKY_MIN_BLUE)
    return float(sky.mean())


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
                action[key] = json.loads(value)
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
