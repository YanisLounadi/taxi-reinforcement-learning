"""Swimmer-v5 environment factory and the action-discretisation wrapper.

DQN needs a finite action set, but Swimmer's native action is a 2-D continuous
torque vector. :class:`DiscretizeAction` lays a regular grid over that Box and
exposes a flat ``Discrete`` space, so the existing deep-Q machinery applies. TD3
uses the native continuous space and skips the wrapper.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

ENV_ID = "Swimmer-v5"


class DiscretizeAction(gym.ActionWrapper):
    """Map a ``Discrete(n_bins ** action_dim)`` index onto the continuous Box.

    Each torque dimension is split into ``n_bins`` evenly-spaced levels across
    ``[low, high]``. The joint action set is the Cartesian product, flattened to
    a single integer index (little-endian over dimensions).
    """

    def __init__(self, env: gym.Env, n_bins: int = 5) -> None:
        super().__init__(env)
        if n_bins < 2:
            raise ValueError(f"n_bins must be >= 2, got {n_bins}")
        box = env.action_space
        if not isinstance(box, gym.spaces.Box):
            raise TypeError(f"DiscretizeAction expects a Box action space, got {box}")

        self.n_bins = n_bins
        self.action_dim = int(np.prod(box.shape))
        self._levels = [
            np.linspace(box.low[d], box.high[d], n_bins, dtype=np.float32)
            for d in range(self.action_dim)
        ]
        self.action_space = gym.spaces.Discrete(n_bins**self.action_dim)

    def action(self, action: int) -> np.ndarray:
        """Decode a discrete index into the continuous torque vector."""
        idx = int(action)
        coords = np.empty(self.action_dim, dtype=np.float32)
        for d in range(self.action_dim):
            coords[d] = self._levels[d][idx % self.n_bins]
            idx //= self.n_bins
        return coords


def make_swimmer_env(
    render_mode: str | None = None,
    seed: int | None = None,
    n_bins: int | None = None,
    max_episode_steps: int | None = None,
) -> gym.Env:
    """Create a Swimmer-v5 env.

    If ``n_bins`` is given, the env is wrapped with :class:`DiscretizeAction`
    (for the DQN agent); otherwise the native continuous action space is kept
    (for TD3). ``seed`` seeds the initial reset for reproducibility.
    ``max_episode_steps`` overrides the default 1000-step truncation (useful for
    quick runs and tests).
    """
    env = gym.make(ENV_ID, render_mode=render_mode, max_episode_steps=max_episode_steps)
    if n_bins is not None:
        env = DiscretizeAction(env, n_bins=n_bins)
    if seed is not None:
        env.reset(seed=seed)
    return env
