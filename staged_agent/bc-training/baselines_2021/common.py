import json
import math
import os
from pathlib import Path

import gym
import numpy as np
import torch as th
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("MINERL_DATA_ROOT", ROOT / "data"))
OUTPUTS = ROOT / "outputs"


def pick_device(name):
    if name != "auto":
        return name
    return "cuda" if th.cuda.is_available() else "cpu"


def start_virtual_display():
    """Start Xvfb for headless Linux. Child processes (Minecraft, SubprocVecEnv workers) inherit it."""
    from pyvirtualdisplay import Display
    Display(visible=False, size=(640, 360)).start()


class NatureCNN(nn.Module):
    """
    CNN from DQN nature paper:
        Mnih, Volodymyr, et al.
        "Human-level control through deep reinforcement learning."
        Nature 518.7540 (2015): 529-533.

    :param input_shape: A three-item tuple telling image dimensions in (C, H, W)
    :param output_dim: Dimensionality of the output vector
    """

    def __init__(self, input_shape, output_dim):
        super().__init__()
        n_input_channels = input_shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=8, stride=4, padding=0),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=0),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass
        with th.no_grad():
            n_flatten = self.cnn(th.zeros(1, *input_shape)).shape[1]

        self.linear = nn.Sequential(
            nn.Linear(n_flatten, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim)
        )

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return self.linear(self.cnn(observations))


class PovOnlyObservation(gym.ObservationWrapper):
    """Keep only the 64x64 RGB image ("pov"); SB3's CnnPolicy needs a Box observation."""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = self.env.observation_space['pov']

    def observation(self, observation):
        return observation['pov']


class ActionShaping(gym.ActionWrapper):
    """
    Turn MineRL's dict action space into 7 discrete actions:
    attack, forward, forward+jump, and camera up/down/right/left by `camera_angle`
    degrees. With always_attack=True every action also attacks.

    If you change self._actions, also change dataset_action_batch_to_actions.
    """
    def __init__(self, env, camera_angle=10, always_attack=False):
        super().__init__(env)

        self.camera_angle = camera_angle
        self.always_attack = always_attack
        self._actions = [
            [('attack', 1)],
            [('forward', 1)],
            [('forward', 1), ('jump', 1)],
            [('camera', [-self.camera_angle, 0])],
            [('camera', [self.camera_angle, 0])],
            [('camera', [0, self.camera_angle])],
            [('camera', [0, -self.camera_angle])],
        ]

        self.actions = []
        for actions in self._actions:
            act = self.env.action_space.noop()
            for a, v in actions:
                act[a] = v
            if self.always_attack:
                act['attack'] = 1
            self.actions.append(act)

        self.action_space = gym.spaces.Discrete(len(self.actions))

    def action(self, action):
        return self.actions[action]


N_ACTIONS = 7


def dataset_action_batch_to_actions(dataset_actions, camera_margin=5, accumulate_turns=True, turn_degrees=10):
    """
    Turn one demo's actions, in order, into indices of ActionShaping's actions.
    Returns -1 for frames with no matching action (no-ops); drop those before training.

    Turns: the agent turns in fixed 10-degree steps, but humans pan smoothly, a few
    degrees per frame. So camera movement is summed over frames (pitch and yaw
    separately), and each time a sum reaches `turn_degrees` that frame is labelled a
    turn and `turn_degrees` is taken off the sum. A smooth 40-degree pan becomes four
    turn labels: the same total rotation the agent can reproduce. If both sums reach
    the threshold together, the larger one goes first.
    accumulate_turns=False is the original per-frame rule (a frame is a turn only if
    it moved more than `camera_margin` degrees); it is kept to verify old caches.
    Without a turn, forward(+jump) comes next, then attack.
    """
    camera_actions = np.asarray(dataset_actions["camera"]).reshape(-1, 2)
    attack_actions = np.asarray(dataset_actions["attack"]).reshape(-1)
    forward_actions = np.asarray(dataset_actions["forward"]).reshape(-1)
    jump_actions = np.asarray(dataset_actions["jump"]).reshape(-1)
    actions = np.zeros((len(camera_actions),), dtype=np.int64)
    pitch_sum, yaw_sum = 0.0, 0.0

    for i in range(len(camera_actions)):
        turn = -1
        if accumulate_turns:
            pitch_sum += float(camera_actions[i][0])
            yaw_sum += float(camera_actions[i][1])
            if max(abs(pitch_sum), abs(yaw_sum)) >= turn_degrees:
                if abs(pitch_sum) >= abs(yaw_sum):
                    turn = 3 if pitch_sum < 0 else 4
                    pitch_sum -= math.copysign(turn_degrees, pitch_sum)
                else:
                    turn = 5 if yaw_sum > 0 else 6
                    yaw_sum -= math.copysign(turn_degrees, yaw_sum)
        elif camera_actions[i][0] < -camera_margin:
            turn = 3
        elif camera_actions[i][0] > camera_margin:
            turn = 4
        elif camera_actions[i][1] > camera_margin:
            turn = 5
        elif camera_actions[i][1] < -camera_margin:
            turn = 6

        if turn != -1:
            actions[i] = turn
        elif forward_actions[i] == 1:
            actions[i] = 2 if jump_actions[i] == 1 else 1
        elif attack_actions[i] == 1:
            actions[i] = 0
        else:
            actions[i] = -1
    return actions


def pov_to_tensor(pov, device):
    """(H, W, C) or (B, H, W, C) uint8 image(s) -> (B, C, H, W) float tensor in [0, 1]."""
    pov = np.asarray(pov, dtype=np.float32)
    if pov.ndim == 3:
        pov = pov[None]
    return th.from_numpy(pov.transpose(0, 3, 1, 2) / 255.0).to(device)


def str_to_act(env, actions):
    """
    Turn a string like 'attack sprint forward', 'craft:planks' or 'camera:[10,0]'
    into a MineRL dict action (space-separated parts are pressed together).
    """
    act = env.action_space.noop()
    for action in actions.split():
        if ":" in action:
            k, v = action.split(':')
            act[k] = json.loads(v) if k == 'camera' else v
        else:
            act[action] = 1
    return act


def get_action_sequence():
    """The scripted part: craft a wooden pickaxe from the logs, then dig down for cobblestone."""
    # make planks, sticks, crafting table and wooden pickaxe:
    action_sequence = []
    action_sequence += [''] * 100
    action_sequence += ['craft:planks'] * 4
    action_sequence += ['craft:stick'] * 2
    action_sequence += ['craft:crafting_table']
    action_sequence += ['camera:[10,0]'] * 18
    action_sequence += ['attack'] * 20
    action_sequence += [''] * 10
    action_sequence += ['jump']
    action_sequence += [''] * 5
    action_sequence += ['place:crafting_table']
    action_sequence += [''] * 10

    # bug: looking straight down at a crafting table doesn't let you craft. So we look up a bit before crafting.
    action_sequence += ['camera:[-1,0]']
    action_sequence += ['nearbyCraft:wooden_pickaxe']
    action_sequence += ['camera:[1,0]']
    action_sequence += [''] * 10
    action_sequence += ['equip:wooden_pickaxe']
    action_sequence += [''] * 10

    # dig down:
    action_sequence += ['attack'] * 600
    action_sequence += [''] * 10

    return action_sequence
