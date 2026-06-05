"""Tests for the continuous replay buffer."""

from __future__ import annotations

import numpy as np

from swimmer.replay import ReplayBuffer


def test_push_and_len_with_ring_overflow():
    rng = np.random.default_rng(0)
    buf = ReplayBuffer(capacity=3, obs_dim=2, action_dim=1, rng=rng)
    for i in range(5):
        buf.push(np.array([i, i]), i, float(i), np.array([i + 1, i + 1]), False)
    assert len(buf) == 3  # capped at capacity


def test_sample_shapes_continuous_actions():
    rng = np.random.default_rng(0)
    buf = ReplayBuffer(
        capacity=10, obs_dim=4, action_dim=2, action_dtype=np.float32, rng=rng
    )
    for _ in range(10):
        buf.push(rng.normal(size=4), rng.normal(size=2), 1.0, rng.normal(size=4), False)
    obs, act, rew, next_obs, done = buf.sample(5)
    assert obs.shape == (5, 4)
    assert act.shape == (5, 2)
    assert rew.shape == (5,)
    assert next_obs.shape == (5, 4)
    assert done.shape == (5,)


def test_sample_discrete_action_dtype_preserved():
    rng = np.random.default_rng(0)
    buf = ReplayBuffer(
        capacity=10, obs_dim=3, action_dim=1, action_dtype=np.int64, rng=rng
    )
    for i in range(10):
        buf.push(np.zeros(3), i % 4, 0.5, np.ones(3), i == 9)
    _, act, _, _, done = buf.sample(4)
    assert act.dtype == np.int64
    assert set(np.unique(done)).issubset({0.0, 1.0})
