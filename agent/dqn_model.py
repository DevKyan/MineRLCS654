#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import torch.nn as nn

class DQN(nn.Module):
    """Dueling Q-network for 64 × 64 RGB Treechop observations."""

    def __init__(self, in_channels=3, num_actions=13):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 4 * 4, 512)  # 64 x 64 input -> 4 x 4 feature map
        self.relu = nn.ReLU()

        self.value_head = nn.Linear(512, 1)
        self.advantage_head = nn.Linear(512, num_actions)

    def forward(self, x):
        # x: [batch_size, 3, 64, 64]
        x = self.relu(self.conv1(x))  # [batch_size, 32, 15, 15]
        x = self.relu(self.conv2(x))  # [batch_size, 64, 6, 6]
        x = self.relu(self.conv3(x))  # [batch_size, 64, 4, 4]
        x = self.flatten(x)           # [batch_size, 1024]
        x = self.relu(self.fc1(x))    # [batch_size, 512]

        value = self.value_head(x)          # [batch_size, 1]
        advantage = self.advantage_head(x)  # [batch_size, num_actions]

        # Center the action scores separately for each observation.
        mean_advantage = advantage.mean(dim=1, keepdim=True)
        q_values = value + (advantage - mean_advantage)

        return q_values  # [batch_size, num_actions]
