"""Tests for the on_episode callback in all agent train() methods."""

from __future__ import annotations

import gymnasium as gym

from taxi_driver.agents.base import BaseAgent
from taxi_driver.core.callbacks import EpisodeMetrics
from taxi_driver.core.config import AgentConfig


def _make_agent(name: str) -> BaseAgent:
    env = gym.make("Taxi-v3")
    config = AgentConfig(seed=42)
    return BaseAgent.get_agent_class(name)(env, config)


class TestCallbackFiringCount:
    """Callback must fire exactly N times for N training episodes."""

    def test_random_callback_count(self):
        agent = _make_agent("random")
        calls: list[EpisodeMetrics] = []
        agent.train(episodes=50, on_episode=calls.append)
        assert len(calls) == 50

    def test_sarsa_callback_count(self):
        agent = _make_agent("sarsa")
        calls: list[EpisodeMetrics] = []
        agent.train(episodes=50, on_episode=calls.append)
        assert len(calls) == 50

    def test_qlearning_callback_count(self):
        agent = _make_agent("qlearning")
        calls: list[EpisodeMetrics] = []
        agent.train(episodes=50, on_episode=calls.append)
        assert len(calls) == 50

    def test_dqn_callback_count(self):
        agent = _make_agent("dqn")
        calls: list[EpisodeMetrics] = []
        agent.train(episodes=20, on_episode=calls.append)
        assert len(calls) == 20


class TestCallbackMetrics:
    """Callback metrics must have correct types and values."""

    def test_episode_numbers_are_1_based(self):
        agent = _make_agent("sarsa")
        calls: list[EpisodeMetrics] = []
        agent.train(episodes=5, on_episode=calls.append)
        assert [m.episode for m in calls] == [1, 2, 3, 4, 5]

    def test_tabular_loss_is_none(self):
        agent = _make_agent("qlearning")
        calls: list[EpisodeMetrics] = []
        agent.train(episodes=5, on_episode=calls.append)
        assert all(m.loss is None for m in calls)

    def test_random_loss_is_none(self):
        agent = _make_agent("random")
        calls: list[EpisodeMetrics] = []
        agent.train(episodes=5, on_episode=calls.append)
        assert all(m.loss is None for m in calls)

    def test_random_epsilon_is_zero(self):
        agent = _make_agent("random")
        calls: list[EpisodeMetrics] = []
        agent.train(episodes=5, on_episode=calls.append)
        assert all(m.epsilon == 0.0 for m in calls)

    def test_dqn_loss_is_float(self):
        agent = _make_agent("dqn")
        calls: list[EpisodeMetrics] = []
        # Train enough episodes to fill replay buffer and produce losses
        agent.train(episodes=100, on_episode=calls.append)
        losses = [m.loss for m in calls if m.loss is not None and m.loss > 0]
        assert len(losses) > 0, "DQN should produce non-zero losses after buffer fills"


class TestTrainWithoutCallback:
    """train() must work identically when no callback is provided."""

    def test_random_no_callback(self):
        agent = _make_agent("random")
        result = agent.train(episodes=10)
        assert len(result.episode_rewards) == 10

    def test_sarsa_no_callback(self):
        agent = _make_agent("sarsa")
        result = agent.train(episodes=10)
        assert len(result.episode_rewards) == 10

    def test_dqn_no_callback(self):
        agent = _make_agent("dqn")
        result = agent.train(episodes=10)
        assert len(result.episode_rewards) == 10
