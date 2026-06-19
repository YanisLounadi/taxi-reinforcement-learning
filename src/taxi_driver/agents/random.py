from __future__ import annotations

import time
from pathlib import Path

from taxi_driver.agents.base import BaseAgent
from taxi_driver.core.callbacks import EpisodeMetrics, OnEpisodeCallback
from taxi_driver.core.config import AgentConfig
from taxi_driver.core.metrics import TrainResult
from taxi_driver.core.serialization import load_model, save_model


class BruteForceAgent(BaseAgent, name="random"):
    """Brute-force agent that takes random actions. Serves as baseline."""

    def __init__(self, env, config: AgentConfig) -> None:
        super().__init__(env, config)
        self._episodes_trained = 0

    def get_action(self, state: int) -> int:
        return self.env.action_space.sample()

    def train(
        self, episodes: int, on_episode: OnEpisodeCallback | None = None
    ) -> TrainResult:
        episode_rewards: list[float] = []
        episode_steps: list[int] = []
        episode_successes: list[bool] = []
        start = time.monotonic()

        for ep in range(episodes):
            state, _ = self.env.reset()
            total_reward = 0.0
            steps = 0
            terminated = truncated = False

            while not terminated and not truncated:
                action = self.get_action(state)
                state, reward, terminated, truncated, _ = self.env.step(action)
                total_reward += float(reward)
                steps += 1

            episode_rewards.append(total_reward)
            episode_steps.append(steps)
            episode_successes.append(terminated)

            if on_episode is not None:
                on_episode(
                    EpisodeMetrics(
                        episode=ep + 1,
                        reward=total_reward,
                        steps=steps,
                        epsilon=0.0,
                        loss=None,
                    )
                )

        self._episodes_trained += episodes
        training_time = time.monotonic() - start
        return TrainResult(
            episode_rewards=episode_rewards,
            episode_steps=episode_steps,
            training_time=training_time,
            episode_successes=episode_successes,
        )

    def save(self, path: Path) -> None:
        save_model(
            path,
            agent_name="random",
            seed=self.seed,
            hyperparams=self.config.hyperparams,
            episodes_trained=self._episodes_trained,
        )

    def load(self, path: Path) -> None:
        data = load_model(path)
        metadata = data["_metadata"]
        self._episodes_trained = metadata.get("episodes_trained", 0)
