"""Fixed-capacity replay buffer for continuous-observation transitions.

Transitions are stored in preallocated numpy arrays (a ring buffer). Actions use
a caller-chosen dtype/width so the same buffer serves both the discrete-index
DQN (``action_dim=1``, int64) and the continuous TD3 (``action_dim=2``, float32).
"""

from __future__ import annotations

import numpy as np


class ReplayBuffer:
    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        action_dim: int,
        *,
        action_dtype: type = np.float32,
        rng: np.random.Generator,
    ) -> None:
        self.capacity = capacity
        self._obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._actions = np.zeros((capacity, action_dim), dtype=action_dtype)
        self._rewards = np.zeros(capacity, dtype=np.float32)
        self._dones = np.zeros(capacity, dtype=np.float32)
        self._rng = rng
        self._idx = 0
        self._size = 0

    def push(
        self,
        obs: np.ndarray,
        action: np.ndarray | int | float,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        i = self._idx
        self._obs[i] = obs
        self._actions[i] = action
        self._rewards[i] = reward
        self._next_obs[i] = next_obs
        self._dones[i] = float(done)
        self._idx = (i + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(
        self, batch_size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sample a batch (with replacement): (obs, action, reward, next_obs, done)."""
        idx = self._rng.integers(0, self._size, size=batch_size)
        return (
            self._obs[idx],
            self._actions[idx],
            self._rewards[idx],
            self._next_obs[idx],
            self._dones[idx],
        )

    def __len__(self) -> int:
        return self._size
