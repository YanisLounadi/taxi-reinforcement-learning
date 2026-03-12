from pathlib import Path

import numpy as np

from taxi_driver.agents.base import BaseAgent
from taxi_driver.core.config import AgentConfig
from taxi_driver.env.wrapper import create_env


def test_registry_lookup():
    cls = BaseAgent.get_agent_class("qlearning")
    assert cls.__name__ == "QLearningAgent"
    assert "qlearning" in BaseAgent.available_agents()


def test_train_returns_valid_result():
    env = create_env(seed=42)
    agent = BaseAgent.get_agent_class("qlearning")(env, AgentConfig(seed=42))
    result = agent.train(episodes=5)

    assert len(result.episode_rewards) == 5
    assert len(result.episode_steps) == 5
    assert result.training_time > 0
    assert isinstance(result.mean_reward, float)
    assert isinstance(result.mean_steps, float)
    assert 0.0 <= result.success_rate <= 1.0
    env.close()


def test_test_returns_valid_result():
    env = create_env(seed=42)
    agent = BaseAgent.get_agent_class("qlearning")(env, AgentConfig(seed=42))
    result = agent.test(episodes=3)

    assert len(result.episode_rewards) == 3
    assert len(result.episode_steps) == 3
    assert len(result.episode_records) == 3
    for record in result.episode_records:
        assert record.step_count == len(record.steps)
    env.close()


def test_save_load_roundtrip(tmp_path: Path):
    env = create_env(seed=42)
    agent = BaseAgent.get_agent_class("qlearning")(env, AgentConfig(seed=42))
    agent.train(episodes=50)

    model_path = tmp_path / "test_model.npz"
    agent.save(model_path)
    assert model_path.exists()

    agent2 = BaseAgent.get_agent_class("qlearning")(env, AgentConfig(seed=42))
    agent2.load(model_path)
    np.testing.assert_array_equal(agent.q_table, agent2.q_table)
    env.close()


def test_get_action_returns_valid_int():
    env = create_env(seed=42)
    agent = BaseAgent.get_agent_class("qlearning")(env, AgentConfig(seed=42))

    for state in [0, 100, 250, 499]:
        action = agent.get_action(state)
        assert isinstance(action, (int, np.integer))
        assert 0 <= action <= 5
    env.close()


def test_q_table_nonzero_after_training():
    env = create_env(seed=42)
    agent = BaseAgent.get_agent_class("qlearning")(env, AgentConfig(seed=42))
    agent.train(episodes=100)

    assert np.any(agent.q_table != 0)
    env.close()


def test_train_returns_episode_epsilons():
    env = create_env(seed=42)
    agent = BaseAgent.get_agent_class("qlearning")(env, AgentConfig(seed=42))
    result = agent.train(episodes=5)

    assert len(result.episode_epsilons) == 5
    assert result.episode_epsilons[0] >= result.episode_epsilons[-1]
    env.close()
