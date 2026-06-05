"""Tests for the Swimmer env factory and action discretisation."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

from swimmer.env import DiscretizeAction, make_swimmer_env


def test_continuous_env_has_native_box_action():
    env = make_swimmer_env(seed=42)
    try:
        assert isinstance(env.action_space, gym.spaces.Box)
        assert env.action_space.shape == (2,)
        assert env.observation_space.shape == (8,)
    finally:
        env.close()


def test_discretised_env_exposes_flat_discrete_space():
    env = make_swimmer_env(n_bins=5, seed=42)
    try:
        assert isinstance(env.action_space, gym.spaces.Discrete)
        assert env.action_space.n == 25  # 5 ** 2
    finally:
        env.close()


def test_discretise_grid_corners_and_uniqueness():
    base = gym.make("Swimmer-v5")
    wrapper = DiscretizeAction(base, n_bins=5)
    try:
        # Little-endian decode: index 0 -> all-min, last -> all-max.
        np.testing.assert_allclose(wrapper.action(0), [-1.0, -1.0])
        np.testing.assert_allclose(wrapper.action(4), [1.0, -1.0])
        np.testing.assert_allclose(wrapper.action(24), [1.0, 1.0])

        decoded = {tuple(wrapper.action(i)) for i in range(25)}
        assert len(decoded) == 25  # every index maps to a distinct torque vector
    finally:
        base.close()


def test_discretised_action_is_float32_vector():
    env = make_swimmer_env(n_bins=3, seed=0)
    try:
        wrapper = env
        while not isinstance(wrapper, DiscretizeAction):
            wrapper = wrapper.env
        act = wrapper.action(0)
        assert act.dtype == np.float32
        assert act.shape == (2,)
    finally:
        env.close()


def test_n_bins_below_two_rejected():
    base = gym.make("Swimmer-v5")
    try:
        with pytest.raises(ValueError):
            DiscretizeAction(base, n_bins=1)
    finally:
        base.close()


def test_discretised_step_runs():
    env = make_swimmer_env(n_bins=5, seed=42)
    try:
        env.reset(seed=42)
        obs, reward, terminated, truncated, _ = env.step(0)
        assert np.asarray(obs).shape == (8,)
        assert isinstance(float(reward), float)
    finally:
        env.close()
