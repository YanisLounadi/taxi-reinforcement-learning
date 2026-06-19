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
from taxi_driver.core.metrics import TrainResult
from taxi_driver.core.serialization import load_model, save_model


def _select_device(state_size: int, hidden_sizes: list[int]) -> torch.device:
    # One-hot discrete states + small batches: CPU beats GPU due to transfer
    # overhead. Only use GPU for very large networks (e.g. image-based DQN).
    total_params = state_size * hidden_sizes[0] if hidden_sizes else 0
    if total_params < 5_000_000:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class _QNetwork(nn.Module):
    def __init__(self, state_size: int, action_size: int, hidden_sizes: list[int]):
        super().__init__()
        self.embedding = nn.Embedding(state_size, hidden_sizes[0])
        layers: list[nn.Module] = [nn.ReLU()]
        prev = hidden_sizes[0]
        for h in hidden_sizes[1:]:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, action_size))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(self.embedding(x))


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

    def __init__(self, env, config: AgentConfig) -> None:
        super().__init__(env, config)
        hp = config.hyperparams
        self.state_size = env.observation_space.n
        self.action_size = env.action_space.n
        self.lr = hp.get("lr", 0.001)
        self.gamma = hp.get("gamma", 0.99)
        self.epsilon = hp.get("epsilon", 1.0)
        self.epsilon_min = hp.get("epsilon_min", 0.01)
        self.epsilon_decay = hp.get("epsilon_decay", 0.9995)
        self.batch_size = hp.get("batch_size", 64)
        self.replay_buffer_size = hp.get("replay_buffer_size", 10000)
        # Target net sync cadence: every N EPISODES by default; when
        # target_update_freq_steps is set it syncs every N env STEPS instead
        # (finer-grained, less abrupt — candidate fix for training variance).
        self.target_update_freq = hp.get("target_update_freq", 100)
        self.target_update_freq_steps = hp.get("target_update_freq_steps", None)
        # Double DQN: pick argmax with policy_net, value it with target_net —
        # removes the max-operator overestimation bias of vanilla DQN.
        self.double_dqn = bool(hp.get("double_dqn", False))
        self.hidden_sizes: list[int] = hp.get("hidden_sizes", [64, 64])
        self.optimize_freq: int = hp.get("optimize_freq", 4)
        self.max_grad_norm: float = hp.get("max_grad_norm", 1.0)

        self._rng = np.random.default_rng(config.seed)
        torch.manual_seed(config.seed)
        # warn_only: fall back with a warning if an op has no deterministic
        # implementation on the current device, rather than crashing.
        torch.use_deterministic_algorithms(True, warn_only=True)

        self.device = _select_device(self.state_size, self.hidden_sizes)

        self.policy_net = _QNetwork(
            self.state_size, self.action_size, self.hidden_sizes
        ).to(self.device)
        self.target_net = _QNetwork(
            self.state_size, self.action_size, self.hidden_sizes
        ).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.replay_buffer = _ReplayBuffer(self.replay_buffer_size)
        self._episodes_trained = 0

    def get_action(self, state: int) -> int:
        with torch.no_grad():
            s = torch.tensor([state], dtype=torch.long, device=self.device)
            return int(self.policy_net(s).argmax(dim=1).item())

    def _epsilon_greedy_action(self, state: int) -> int:
        if self._rng.random() < self.epsilon:
            return int(self._rng.integers(0, self.action_size))
        return self.get_action(state)

    def _encode_batch(self, states: tuple[int, ...]) -> torch.Tensor:
        return torch.tensor(states, dtype=torch.long, device=self.device)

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
            if self.double_dqn:
                next_actions = self.policy_net(next_state_batch).argmax(
                    dim=1, keepdim=True
                )
                next_q_values = (
                    self.target_net(next_state_batch).gather(1, next_actions).squeeze(1)
                )
            else:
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
        episode_losses: list[float | None] = []
        episode_epsilons: list[float] = []
        episode_successes: list[bool] = []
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

                if (
                    self.target_update_freq_steps is not None
                    and total_steps % self.target_update_freq_steps == 0
                ):
                    self.target_net.load_state_dict(self.policy_net.state_dict())

            episode_rewards.append(total_reward)
            episode_steps.append(steps)
            episode_successes.append(terminated)
            # None (not 0.0) when no optimizer step ran, so loss curves are not
            # dragged down by artificial zeros before the buffer fills.
            ep_mean_loss = sum(ep_losses) / len(ep_losses) if ep_losses else None
            episode_losses.append(ep_mean_loss)
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

            if (
                self.target_update_freq_steps is None
                and (ep + 1) % self.target_update_freq == 0
            ):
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
            episode_successes=episode_successes,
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
        self.policy_net = _QNetwork(self.state_size, self.action_size, hidden_sizes).to(
            self.device
        )
        self.target_net = _QNetwork(self.state_size, self.action_size, hidden_sizes).to(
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
