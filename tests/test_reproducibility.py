"""End-to-end reproducibility and evaluation-protocol tests.

These tests are the executable proof behind the seed-system claims:
1. Two from-scratch runs with the same seed are bit-identical.
2. Evaluation start states do not depend on training length (train/eval
   seed decoupling).
3. Exhaustive evaluation covers each of the 300 valid start states once.
"""

from __future__ import annotations

import pytest

import taxi_driver.agents  # noqa: F401 — populate registry
from taxi_driver.agents.base import BaseAgent
from taxi_driver.core.config import AgentConfig
from taxi_driver.env.wrapper import (
    N_INITIAL_STATES,
    create_env,
    decode_state,
    valid_initial_states,
)

ALL_AGENTS = ["random", "sarsa", "qlearning", "dqn"]


def _train_and_test(agent_name: str, seed: int, train_episodes: int):
    env = create_env(seed=seed)
    agent = BaseAgent.get_agent_class(agent_name)(env, AgentConfig(seed=seed))
    train = agent.train(episodes=train_episodes)
    test = agent.test(episodes=5)
    env.close()
    return train, test


@pytest.mark.parametrize("agent_name", ALL_AGENTS)
def test_same_seed_same_results(agent_name: str) -> None:
    """Two from-scratch runs with the same seed produce identical metrics."""
    train_a, test_a = _train_and_test(agent_name, seed=42, train_episodes=30)
    train_b, test_b = _train_and_test(agent_name, seed=42, train_episodes=30)

    assert train_a.episode_rewards == train_b.episode_rewards
    assert train_a.episode_steps == train_b.episode_steps
    assert test_a.episode_rewards == test_b.episode_rewards
    assert test_a.episode_steps == test_b.episode_steps
    assert test_a.episode_successes == test_b.episode_successes


def test_eval_states_independent_of_training_length() -> None:
    """Changing train episodes must not change the evaluated start states."""
    _, test_short = _train_and_test("qlearning", seed=42, train_episodes=10)
    _, test_long = _train_and_test("qlearning", seed=42, train_episodes=50)

    starts_short = [r.initial_state for r in test_short.episode_records]
    starts_long = [r.initial_state for r in test_long.episode_records]
    assert starts_short == starts_long


def test_valid_initial_states_enumeration() -> None:
    """300 unique states, all matching Taxi-v3's reset constraints."""
    states = valid_initial_states()
    assert len(states) == N_INITIAL_STATES
    assert len(set(states)) == N_INITIAL_STATES

    env = create_env(seed=0)
    decode = env.unwrapped.decode
    for s in states:
        _row, _col, pass_loc, dest = decode(s)
        assert 0 <= pass_loc <= 3  # passenger at a depot, never in the taxi
        assert pass_loc != dest
    env.close()


def test_decode_state_matches_env() -> None:
    """decode_state is the exact inverse of the env's encode, for all 500 states."""
    env = create_env(seed=0)
    encode = env.unwrapped.encode
    for state in range(500):
        row, col, pass_loc, dest = decode_state(state)
        assert encode(row, col, pass_loc, dest) == state
    env.close()


def test_exhaustive_eval_covers_all_states() -> None:
    """test_exhaustive() plays exactly one episode per valid start state."""
    env = create_env(seed=42)
    agent = BaseAgent.get_agent_class("qlearning")(env, AgentConfig(seed=42))
    agent.train(episodes=50)

    result = agent.test_exhaustive()
    env.close()

    assert result.eval_mode == "exhaustive"
    assert len(result.episode_records) == N_INITIAL_STATES
    starts = [r.initial_state for r in result.episode_records]
    assert sorted(starts) == sorted(valid_initial_states())
    # Each record's first transition must actually leave from its start state.
    for record in result.episode_records:
        assert record.steps[0][0] == record.initial_state


def test_success_flag_uses_termination() -> None:
    """A delivery counts as success even when the net reward is <= 0."""
    env = create_env(seed=42)
    agent = BaseAgent.get_agent_class("qlearning")(env, AgentConfig(seed=42))
    agent.train(episodes=200)
    result = agent.test(episodes=20)
    env.close()

    for record in result.episode_records:
        if record.success:
            assert record.steps[-1][2] == 20.0  # last transition is the dropoff
        else:
            assert record.step_count == 200  # truncated by the TimeLimit wrapper
