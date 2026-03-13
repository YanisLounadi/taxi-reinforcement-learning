from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from taxi_driver.agents.base import BaseAgent
from taxi_driver.core.config import AgentConfig
from taxi_driver.core.metrics import EpisodeRecord, TestResult, TrainResult
from taxi_driver.core.serialization import load_model, save_model


class SarsaAgent(BaseAgent, name="sarsa"):
    """SARSA (on-policy TD control) agent for Taxi-v3."""

    def __init__(self, env, config: AgentConfig) -> None:
        super().__init__(env, config)
        n_states = env.observation_space.n
        n_actions = env.action_space.n
        self._n_states = n_states
        self._n_actions = n_actions
        self._q_table = np.zeros((n_states, n_actions))
        self._episodes_trained = 0
        self._rng = np.random.default_rng(self.seed)

        hp = config.hyperparams
        self._alpha = hp.get("alpha", 0.1)
        self._gamma = hp.get("gamma", 0.99)
        self._epsilon = hp.get("epsilon", 1.0)
        self._epsilon_min = hp.get("epsilon_min", 0.01)
        self._epsilon_decay = hp.get("epsilon_decay", 0.9995)

    def _epsilon_greedy_action(self, state: int, epsilon: float) -> int:
        if self._rng.random() < epsilon:
            return int(self._rng.integers(0, self._n_actions))
        return int(np.argmax(self._q_table[state]))

    def get_action(self, state: int) -> int:
        return int(np.argmax(self._q_table[state]))

    def train(self, episodes: int) -> TrainResult:
        episode_rewards: list[float] = []
        episode_steps: list[int] = []
        start = time.monotonic()
        epsilon = self._epsilon

        for _ in range(episodes):
            state, _ = self.env.reset()
            action = self._epsilon_greedy_action(state, epsilon)
            total_reward = 0.0
            steps = 0
            terminated = truncated = False

            while not terminated and not truncated:
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                total_reward += float(reward)
                steps += 1

                if terminated or truncated:
                    self._q_table[state, action] += self._alpha * (
                        reward - self._q_table[state, action]
                    )
                    break

                next_action = self._epsilon_greedy_action(next_state, epsilon)
                self._q_table[state, action] += self._alpha * (
                    reward
                    + self._gamma * self._q_table[next_state, next_action]
                    - self._q_table[state, action]
                )
                state, action = next_state, next_action

            episode_rewards.append(total_reward)
            episode_steps.append(steps)
            epsilon = max(self._epsilon_min, epsilon * self._epsilon_decay)

        self._episodes_trained += episodes
        training_time = time.monotonic() - start
        return TrainResult(
            episode_rewards=episode_rewards,
            episode_steps=episode_steps,
            training_time=training_time,
        )

    def test(self, episodes: int) -> TestResult:
        episode_rewards: list[float] = []
        episode_steps: list[int] = []
        episode_records: list[EpisodeRecord] = []

        for _ in range(episodes):
            state, _ = self.env.reset()
            total_reward = 0.0
            steps_list: list[tuple[int, int, float, int]] = []
            terminated = truncated = False

            while not terminated and not truncated:
                action = self.get_action(state)
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                steps_list.append((state, action, float(reward), next_state))
                total_reward += float(reward)
                state = next_state

            episode_rewards.append(total_reward)
            episode_steps.append(len(steps_list))
            episode_records.append(
                EpisodeRecord(
                    steps=steps_list,
                    total_reward=total_reward,
                    step_count=len(steps_list),
                    success=total_reward > 0,
                )
            )

        return TestResult(
            episode_rewards=episode_rewards,
            episode_steps=episode_steps,
            episode_records=episode_records,
        )

    def save(self, path: Path) -> None:
        save_model(
            path,
            agent_name="sarsa",
            seed=self.seed,
            hyperparams=self.config.hyperparams,
            episodes_trained=self._episodes_trained,
            q_table=self._q_table,
        )

    def load(self, path: Path) -> None:
        data = load_model(path)
        if "q_table" not in data:
            raise ValueError("Invalid model file: missing q_table")
        q_table = data["q_table"]
        expected_shape = (self._n_states, self._n_actions)
        if q_table.shape != expected_shape:
            raise ValueError(
                f"Invalid model file: q_table shape {q_table.shape} "
                f"does not match env {expected_shape}"
            )
        self._q_table = q_table
        metadata = data["_metadata"]
        self._episodes_trained = metadata.get("episodes_trained", 0)
