"""Optional real Gymnasium adapter; no autoreset or invented transitions."""
import gymnasium as gym
import numpy as np

from .env import CDDAEnv


class GymCDDAEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, *args, render_mode=None, **kwargs):
        if render_mode not in (None, "rgb_array"):
            raise ValueError("Unsupported render_mode")
        self.render_mode = render_mode
        self.env = CDDAEnv(*args, **kwargs)
        self.action_space = gym.spaces.Discrete(self.env.action_space.n)
        self.observation_space = gym.spaces.Box(
            0, 255, shape=self.env.observation_space.shape, dtype=np.uint8)

    def reset(self, *, seed=None, options=None):
        # Game seed must be selected by launcher until the wire supports it.
        observation, info = self.env.reset(seed=seed, options=options)
        super().reset(seed=seed)
        return observation, info

    def step(self, action):
        return self.env.step(action)

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()
