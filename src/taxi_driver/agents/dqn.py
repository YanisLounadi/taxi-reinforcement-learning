from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from taxi_driver.agents.base import BaseAgent
from taxi_driver.core.callbacks import EpisodeMetrics, OnEpisodeCallback
from taxi_driver.core.config import AgentConfig
from taxi_driver.core.metrics import EpisodeRecord, TestResult, TrainResult
from taxi_driver.core.serialization import load_model, save_model


def _select_device(state_size: int, hidden_sizes: list[int]) -> torch.device:
    # Small networks are faster on CPU due to MPS/CUDA transfer overhead.
    total_params = state_size * hidden_sizes[0] if hidden_sizes else 0
    if total_params < 100_000:
        return torch.device("cpu")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class _QNetwork(nn.Module):
    def __init__(self, state_size: int, action_size: int, hidden_sizes: list[int]):
        super().__init__()
        layers: list[nn.Module] = []
        prev = state_size
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, action_size))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class _ReplayBuffer:
    def __init__(self, maxlen: int):
        self.buffer: deque[tuple[int, int, float, int, bool]] = deque(maxlen=maxlen)

    def push(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        terminated: bool,
    ) -> None:
        self.buffer.append((state, action, reward, next_state, terminated))

    def sample(
        self, batch_size: int, rng: np.random.Generator
    ) -> list[tuple[int, int, float, int, bool]]:
        indices = rng.choice(len(self.buffer), size=batch_size, replace=False)
        return [self.buffer[i] for i in indices]

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent(BaseAgent, name="dqn"):
    """Deep Q-Network agent using PyTorch."""

    STATE_SIZE = 500
    ACTION_SIZE = 6

    def __init__(self, env, config: AgentConfig) -> None:
        super().__init__(env, config)
        hp = config.hyperparams
        self.lr = hp.get("lr", 0.001)
        self.gamma = hp.get("gamma", 0.99)
        self.epsilon = hp.get("epsilon", 1.0)
        self.epsilon_min = hp.get("epsilon_min", 0.01)
        self.epsilon_decay = hp.get("epsilon_decay", 0.9995)
        self.batch_size = hp.get("batch_size", 64)
        self.replay_buffer_size = hp.get("replay_buffer_size", 10000)
        self.target_update_freq = hp.get("target_update_freq", 100)
        self.hidden_sizes: list[int] = hp.get("hidden_sizes", [64, 64])
        self.optimize_freq: int = hp.get("optimize_freq", 4)
        self.max_grad_norm: float = hp.get("max_grad_norm", 1.0)

        self._rng = np.random.default_rng(config.seed)
        torch.manual_seed(config.seed)

        self.device = _select_device(self.STATE_SIZE, self.hidden_sizes)

        self.policy_net = _QNetwork(
            self.STATE_SIZE, self.ACTION_SIZE, self.hidden_sizes
        ).to(self.device)
        self.target_net = _QNetwork(
            self.STATE_SIZE, self.ACTION_SIZE, self.hidden_sizes
        ).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.replay_buffer = _ReplayBuffer(self.replay_buffer_size)
        self._episodes_trained = 0

    def _encode_state(self, state: int) -> torch.Tensor:
        one_hot = torch.zeros(self.STATE_SIZE, device=self.device)
        one_hot[state] = 1.0
        return one_hot

    def get_action(self, state: int) -> int:
        with torch.no_grad():
            q_values = self.policy_net(self._encode_state(state).unsqueeze(0))
            return int(q_values.argmax(dim=1).item())

    def _epsilon_greedy_action(self, state: int) -> int:
        if self._rng.random() < self.epsilon:
            return int(self._rng.integers(0, self.ACTION_SIZE))
        return self.get_action(state)

    def _encode_batch(self, states: tuple[int, ...]) -> torch.Tensor:
        indices = torch.tensor(states, dtype=torch.long, device=self.device)
        batch = torch.zeros(len(states), self.STATE_SIZE, device=self.device)
        batch.scatter_(1, indices.unsqueeze(1), 1.0)
        return batch

    def _optimize(self) -> float | None:
        if len(self.replay_buffer) < self.batch_size:
            return None

        batch = self.replay_buffer.sample(self.batch_size, self._rng)
        states, actions, rewards, next_states, terminateds = zip(*batch)

        state_batch = self._encode_batch(states)
        action_batch = torch.tensor(
            actions, dtype=torch.long, device=self.device
        ).unsqueeze(1)
        reward_batch = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        next_state_batch = self._encode_batch(next_states)
        terminated_batch = torch.tensor(
            terminateds, dtype=torch.float32, device=self.device
        )

        q_values = self.policy_net(state_batch).gather(1, action_batch).squeeze(1)

        with torch.no_grad():
            next_q_values = self.target_net(next_state_batch).max(dim=1).values
            td_targets = reward_batch + self.gamma * next_q_values * (
                1 - terminated_batch
            )

        loss = nn.functional.mse_loss(q_values, td_targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.max_grad_norm)
        self.optimizer.step()

        return loss.item()

    def train(
        self, episodes: int, on_episode: OnEpisodeCallback | None = None
    ) -> TrainResult:
        episode_rewards: list[float] = []
        episode_steps: list[int] = []
        episode_losses: list[float] = []
        episode_epsilons: list[float] = []
        start = time.monotonic()
        total_steps = 0

        for ep in range(episodes):
            state, _ = self.env.reset()
            total_reward = 0.0
            steps = 0
            terminated = truncated = False
            ep_losses: list[float] = []

            episode_epsilons.append(self.epsilon)

            while not terminated and not truncated:
                action = self._epsilon_greedy_action(state)
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                self.replay_buffer.push(
                    state, action, float(reward), next_state, terminated
                )

                if total_steps % self.optimize_freq == 0:
                    loss = self._optimize()
                    if loss is not None:
                        ep_losses.append(loss)

                total_reward += float(reward)
                steps += 1
                total_steps += 1
                state = next_state

            episode_rewards.append(total_reward)
            episode_steps.append(steps)
            ep_mean_loss = sum(ep_losses) / len(ep_losses) if ep_losses else 0.0
            episode_losses.append(ep_mean_loss)
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

            if (ep + 1) % self.target_update_freq == 0:
                self.target_net.load_state_dict(self.policy_net.state_dict())

            if on_episode is not None:
                on_episode(
                    EpisodeMetrics(
                        episode=ep + 1,
                        reward=total_reward,
                        steps=steps,
                        epsilon=self.epsilon,
                        loss=ep_mean_loss,
                    )
                )

        self._episodes_trained += episodes
        training_time = time.monotonic() - start
        return TrainResult(
            episode_rewards=episode_rewards,
            episode_steps=episode_steps,
            training_time=training_time,
            episode_losses=episode_losses,
            episode_epsilons=episode_epsilons,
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
        arrays: dict[str, Any] = {}
        for key, param in self.policy_net.state_dict().items():
            arrays[f"policy_{key.replace('.', '__')}"] = param.cpu().numpy()
        for key, param in self.target_net.state_dict().items():
            arrays[f"target_{key.replace('.', '__')}"] = param.cpu().numpy()

        save_model(
            path,
            agent_name="dqn",
            seed=self.seed,
            hyperparams={
                **self.config.hyperparams,
                "hidden_sizes": self.hidden_sizes,
            },
            episodes_trained=self._episodes_trained,
            **arrays,
        )

    def load(self, path: Path) -> None:
        data = load_model(path)
        metadata = data["_metadata"]
        self._episodes_trained = metadata.get("episodes_trained", 0)

        hidden_sizes = metadata.get("hyperparams", {}).get(
            "hidden_sizes", self.hidden_sizes
        )
        self.policy_net = _QNetwork(self.STATE_SIZE, self.ACTION_SIZE, hidden_sizes).to(
            self.device
        )
        self.target_net = _QNetwork(self.STATE_SIZE, self.ACTION_SIZE, hidden_sizes).to(
            self.device
        )

        policy_state_dict = {}
        target_state_dict = {}
        for key, value in data.items():
            if key.startswith("policy_"):
                real_key = key[len("policy_") :].replace("__", ".")
                policy_state_dict[real_key] = torch.from_numpy(value).to(self.device)
            elif key.startswith("target_"):
                real_key = key[len("target_") :].replace("__", ".")
                target_state_dict[real_key] = torch.from_numpy(value).to(self.device)

        self.policy_net.load_state_dict(policy_state_dict)
        self.target_net.load_state_dict(target_state_dict)
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
