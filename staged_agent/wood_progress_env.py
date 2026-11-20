import gym
import numpy as np


class WoodProgressReward(gym.Wrapper):
    def __init__(self, env, target_logs=6, terminate_on_target=True,
                 max_episode_steps=4000, bonus_three=2.0, bonus_target=15.0):
        super().__init__(env)
        self.target_logs = target_logs
        self.terminate_on_target = terminate_on_target
        self.max_episode_steps = max_episode_steps
        self.bonus_three = bonus_three
        self.bonus_target = bonus_target
        self.previous_logs = 0
        self.steps = 0
        self.reached_three = False
        self.reached_target = False

    @staticmethod
    def get_log_count(observation):
        inventory = observation.get("inventory", {})
        value = inventory.get("log", 0)
        return int(np.asarray(value).reshape(-1)[0])

    def reset(self, **kwargs):
        observation = self.env.reset(**kwargs)
        self.steps = 0
        self.previous_logs = self.get_log_count(observation)
        self.reached_three = self.previous_logs >= 3
        self.reached_target = self.previous_logs >= self.target_logs
        return observation

    def step(self, action):
        observation, _, done, info = self.env.step(action)
        info = dict(info or {})
        self.steps += 1

        current_logs = self.get_log_count(observation)
        new_logs = max(0, min(current_logs, self.target_logs)
                          - min(self.previous_logs, self.target_logs))
        reward = float(new_logs)

        if not self.reached_three and current_logs >= 3:
            reward += self.bonus_three
            self.reached_three = True

        if not self.reached_target and current_logs >= self.target_logs:
            reward += self.bonus_target
            self.reached_target = True

        if done and current_logs < self.target_logs:
            reward -= 1.0

        if not done:
            if self.terminate_on_target and current_logs >= self.target_logs:
                done = True
            elif self.steps >= self.max_episode_steps:
                done = True
                info["TimeLimit.truncated"] = True

        self.previous_logs = current_logs
        info["wood_logs"] = current_logs
        info["wood_success"] = current_logs >= self.target_logs
        return observation, reward, done, info