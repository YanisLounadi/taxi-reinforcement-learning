"""Smoke tests for the Swimmer agents (DQN discretised + TD3)."""

from __future__ import annotations

import gymnasium as gym
import numpy as np

import swimmer.agents  # noqa: F401 - registers the agents
from swimmer.env import DiscretizeAction
from taxi_driver.agents.base import BaseAgent
from taxi_driver.core.config import AgentConfig
from taxi_driver.core.metrics import TestResult as _TestResult
from taxi_driver.core.metrics import TrainResult


def _dqn_env():
    return DiscretizeAction(gym.make("Swimmer-v5", max_episode_steps=30), n_bins=3)


def _td3_env(render_mode=None):
    return gym.make("Swimmer-v5", max_episode_steps=30, render_mode=render_mode)


def test_agents_are_registered():
    assert "swimmer-dqn" in BaseAgent.available_agents()
    assert "swimmer-td3" in BaseAgent.available_agents()


def test_dqn_train_and_test_shapes():
    env = _dqn_env()
    try:
        agent = BaseAgent.get_agent_class("swimmer-dqn")(
            env, AgentConfig(seed=0, hyperparams={"batch_size": 16})
        )
        train = agent.train(episodes=3)
        assert isinstance(train, TrainResult)
        assert len(train.episode_rewards) == 3
        assert len(train.episode_epsilons) == 3
        test = agent.test(episodes=2)
        assert isinstance(test, _TestResult)
        assert len(test.episode_rewards) == 2
    finally:
        env.close()


def test_dqn_save_load_roundtrip(tmp_path):
    env = _dqn_env()
    try:
        agent = BaseAgent.get_agent_class("swimmer-dqn")(
            env, AgentConfig(seed=0, hyperparams={"batch_size": 16})
        )
        agent.train(episodes=2)
        state, _ = env.reset(seed=1)
        before = agent.get_action(state)

        path = tmp_path / "dqn.npz"
        agent.save(path)
        fresh = BaseAgent.get_agent_class("swimmer-dqn")(
            env, AgentConfig(seed=99, hyperparams={"batch_size": 16})
        )
        fresh.load(path)
        assert fresh.get_action(state) == before
    finally:
        env.close()


def test_td3_train_action_bounds():
    env = _td3_env()
    try:
        agent = BaseAgent.get_agent_class("swimmer-td3")(
            env, AgentConfig(seed=0, hyperparams={"batch_size": 16, "start_steps": 10})
        )
        train = agent.train(episodes=3)
        assert len(train.episode_rewards) == 3
        action = agent.get_action(env.observation_space.sample())
        assert np.asarray(action).shape == (2,)
        assert np.all(np.abs(action) <= 1.0 + 1e-6)
    finally:
        env.close()


def test_td3_save_load_roundtrip(tmp_path):
    env = _td3_env()
    try:
        agent = BaseAgent.get_agent_class("swimmer-td3")(
            env, AgentConfig(seed=0, hyperparams={"batch_size": 16, "start_steps": 10})
        )
        agent.train(episodes=2)
        state, _ = env.reset(seed=1)
        before = agent.get_action(state)

        path = tmp_path / "td3.npz"
        agent.save(path)
        fresh = BaseAgent.get_agent_class("swimmer-td3")(
            env, AgentConfig(seed=99, hyperparams={"batch_size": 16})
        )
        fresh.load(path)
        np.testing.assert_allclose(fresh.get_action(state), before, rtol=1e-5)
    finally:
        env.close()
