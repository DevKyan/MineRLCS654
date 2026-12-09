import numpy as np
import torch as th
from torch import nn

from env_components import STACK_SPACING, stacked_frames


class NatureCNN(nn.Module):
    """
    CNN architecture used by the behavioral cloning baseline.
    """

    def __init__(self, input_shape, output_dim):
        super().__init__()

        n_input_channels = input_shape[0]

        self.cnn = nn.Sequential(
            nn.Conv2d(
                n_input_channels,
                32,
                kernel_size=8,
                stride=4,
            ),
            nn.ReLU(),

            nn.Conv2d(
                32,
                64,
                kernel_size=4,
                stride=2,
            ),
            nn.ReLU(),

            nn.Conv2d(
                64,
                64,
                kernel_size=3,
                stride=1,
            ),
            nn.ReLU(),

            nn.Flatten(),
        )

        with th.no_grad():
            n_flatten = self.cnn(
                th.zeros(1, *input_shape)
            ).shape[1]

        self.linear = nn.Sequential(
            nn.Linear(n_flatten, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim),
        )

    def forward(self, observations):
        return self.linear(self.cnn(observations))


class BCAgent:
    """
    Adapter that gives the BC policy the same interface as PPOAgent.
    """

    def __init__(self, model_path, action_space, device="cpu", temperature=1.0):
        # Temperature below 1 sharpens the action choice: unsure, low-probability
        # actions (random turns) mostly disappear, confident ones stay.
        if temperature <= 0:
            raise ValueError("temperature must be above 0, got {}".format(temperature))

        self.temperature = temperature
        self.device = th.device(device)
        self.action_space = action_space

        state_dict = th.load(
            model_path,
            map_location=self.device,
        )

        # A model trained with --stack N takes N frames (3 color channels each).
        self.n_frames = state_dict["cnn.0.weight"].shape[1] // 3
        self.history_length = (self.n_frames - 1) * STACK_SPACING + 1
        self.history = []

        self.network = NatureCNN(
            input_shape=(3 * self.n_frames, 64, 64),
            output_dim=action_space.n,
        ).to(self.device)

        self.network.load_state_dict(state_dict)
        self.network.eval()

        self.action_indices = np.arange(action_space.n)

    def reset(self):
        """
        Start a new stage visit: forget earlier frames (the first frame is repeated
        until enough history exists, as in training).
        """
        self.history = []

    def get_action(self, observation):
        """
        Convert an HWC uint8 POV observation into a discrete action.
        """

        self.history.append(observation)
        self.history = self.history[-self.history_length:]
        stacked = stacked_frames(self.history, self.n_frames)

        image = stacked.transpose(2, 0, 1)
        image = image.astype(np.float32) / 255.0

        tensor = th.from_numpy(
            image[None]
        ).to(self.device)

        with th.no_grad():
            logits = self.network(tensor) / self.temperature
            probabilities = th.softmax(
                logits,
                dim=1,
            )[0]

        probabilities = probabilities.cpu().numpy()

        return int(
            np.random.choice(
                self.action_indices,
                p=probabilities,
            )
        )