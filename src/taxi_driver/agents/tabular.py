from __future__ import annotations

import time
from abc import abstractmethod
from pathlib import Path

import numpy as np

from taxi_driver.agents.base import BaseAgent
from taxi_driver.core.callbacks import EpisodeMetrics, OnEpisodeCallback
from taxi_driver.core.config import AgentConfig
from taxi_driver.core.metrics import TrainResult
from taxi_driver.core.serialization import load_model, save_model


class TabularAgent(BaseAgent):
    """Abstract base for tabular Q-learning variants (SARSA, Q-Learning)."""

    def __init__(self, env, config: AgentConfig) -> None:
        super().__init__(env, config)
        hp = config.hyperparams
        self.alpha = hp.get("alpha", 0.1)
        self.gamma = hp.get("gamma", 0.99)
        self.epsilon = hp.get("epsilon", 1.0)
        self.epsilon_min = hp.get("epsilon_min", 0.01)
        self.epsilon_decay = hp.get("epsilon_decay", 0.9995)
        self.state_size = env.observation_space.n
        self.action_size = env.action_space.n
        self.q_table = np.zeros((self.state_size, self.action_size))
        self._rng = np.random.default_rng(config.seed)
        self._episodes_trained = 0

    def get_action(self, state: int) -> int:
        return int(np.argmax(self.q_table[state]))

    def _epsilon_greedy_action(self, state: int) -> int:
        if self._rng.random() < self.epsilon:
            return int(self._rng.integers(0, self.action_size))
        return int(np.argmax(self.q_table[state]))

    @abstractmethod
    def _update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        terminated: bool,
        **kwargs,
    ) -> None: ...

    def _end_episode(self) -> None:
        """Hook called once per episode after its last step.

        TD methods (SARSA, Q-Learning) update per step and ignore it; Monte
        Carlo defers all updates to this point, where the full return is known.
        """

    def train(
        self, episodes: int, on_episode: OnEpisodeCallback | None = None
    ) -> TrainResult:
        episode_rewards: list[float] = []
        episode_steps: list[int] = []
        episode_epsilons: list[float] = []
        episode_successes: list[bool] = []
        start = time.monotonic()

        for ep in range(episodes):
            state, _ = self.env.reset()
            action = self._epsilon_greedy_action(state)
            total_reward = 0.0
            steps = 0
            terminated = truncated = False

            episode_epsilons.append(self.epsilon)

            while not terminated and not truncated:
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                next_action = self._epsilon_greedy_action(next_state)
                self._update(
                    state,
                    action,
                    float(reward),
                    next_state,
                    terminated,
                    next_action=next_action,
                )
                total_reward += float(reward)
                steps += 1
                state = next_state
                action = next_action

            self._end_episode()
            episode_rewards.append(total_reward)
            episode_steps.append(steps)
            episode_successes.append(terminated)
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

            if on_episode is not None:
                on_episode(
                    EpisodeMetrics(
                        episode=ep + 1,
                        reward=total_reward,
                        steps=steps,
                        epsilon=self.epsilon,
                        loss=None,
                    )
                )

        self._episodes_trained += episodes
        training_time = time.monotonic() - start
        return TrainResult(
            episode_rewards=episode_rewards,
            episode_steps=episode_steps,
            training_time=training_time,
            episode_epsilons=episode_epsilons,
            episode_successes=episode_successes,
        )

    def save(self, path: Path) -> None:
        save_model(
            path,
            agent_name=self._agent_name,
            seed=self.seed,
            hyperparams=self.config.hyperparams,
            episodes_trained=self._episodes_trained,
            q_table=self.q_table,
        )

    def load(self, path: Path) -> None:
        data = load_model(path)
        metadata = data["_metadata"]
        self._episodes_trained = metadata.get("episodes_trained", 0)
        self.q_table = data["q_table"]
