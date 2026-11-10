"""Test-only stand-in for the parts of gym 0.19 the agent uses (no MineRL, no Java)."""
import types


class Wrapper:
    def __init__(self, env):
        self.env = env
        self.observation_space = getattr(env, "observation_space", None)
        self.action_space = getattr(env, "action_space", None)

    def step(self, action):
        return self.env.step(action)

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def seed(self, seed=None):
        return self.env.seed(seed)

    def close(self):
        return self.env.close()


class ObservationWrapper(Wrapper):
    def reset(self, **kwargs):
        return self.observation(self.env.reset(**kwargs))

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return self.observation(obs), reward, done, info


class ActionWrapper(Wrapper):
    def step(self, action):
        return self.env.step(self.action(action))


class Discrete:
    def __init__(self, n):
        self.n = n


class TimeLimit(Wrapper):
    def __init__(self, env, max_episode_steps):
        super().__init__(env)
        self._max_steps, self._t = max_episode_steps, 0

    def reset(self, **kwargs):
        self._t = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        self._t += 1
        if self._t >= self._max_steps:
            done = True
            info["TimeLimit.truncated"] = True
        return obs, reward, done, info


spaces = types.SimpleNamespace(Discrete=Discrete)
wrappers = types.SimpleNamespace(TimeLimit=TimeLimit)
