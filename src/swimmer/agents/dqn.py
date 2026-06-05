"""Deep Q-learning over a discretised Swimmer action grid.

Faithful to the "deep Q-learning" brief: the env is wrapped with
:class:`swimmer.env.DiscretizeAction` so the action set is finite, while the
8-D continuous observation feeds an MLP Q-network (no embedding, unlike the
Taxi DQN). Reuses taxi_driver's BaseAgent registry, metrics and serialization.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from swimmer.networks import MLPQNetwork
from swimmer.replay import ReplayBuffer
from taxi_driver.agents.base import BaseAgent
from taxi_driver.core.callbacks import EpisodeMetrics, OnEpisodeCallback
from taxi_driver.core.config import AgentConfig
from taxi_driver.core.metrics import TestResult, TrainResult
from taxi_driver.core.serialization import load_model, save_model


class SwimmerDQNAgent(BaseAgent, name="swimmer-dqn"):
    """DQN for Swimmer with a discrete action grid.

    Expects ``env`` to already expose a ``Discrete`` action space (i.e. wrapped
    with ``DiscretizeAction``) and a continuous Box observation space.
    """

    def __init__(self, env, config: AgentConfig) -> None:
        super().__init__(env, config)
        hp = config.hyperparams
        self.obs_dim = int(np.prod(env.observation_space.shape))
        self.action_size = int(env.action_space.n)

        self.lr = hp.get("lr", 1e-3)
        # High gamma: Swimmer rewards a sustained stroke over a long horizon;
        # the usual 0.99 plateaus the agent at a feeble crawl.
        self.gamma = hp.get("gamma", 0.999)
        self.epsilon = hp.get("epsilon", 1.0)
        self.epsilon_min = hp.get("epsilon_min", 0.05)
        self.epsilon_decay = hp.get("epsilon_decay", 0.999)
        self.batch_size = hp.get("batch_size", 128)
        self.replay_buffer_size = hp.get("replay_buffer_size", 100_000)
        self.target_update_freq = hp.get("target_update_freq", 10)  # in episodes
        self.hidden_sizes: list[int] = hp.get("hidden_sizes", [256, 256])
        self.optimize_freq = hp.get("optimize_freq", 1)  # env steps per optimise
        self.max_grad_norm = hp.get("max_grad_norm", 10.0)

        self._rng = np.random.default_rng(config.seed)
        torch.manual_seed(config.seed)
        # Small MLP: CPU avoids host<->device transfer overhead, and a single
        # thread beats multi-threading here — OpenMP oversubscription on tiny
        # batches adds coordination overhead and collapses under system load.
        torch.set_num_threads(1)
        self.device = torch.device("cpu")

        self.policy_net = MLPQNetwork(
            self.obs_dim, self.action_size, self.hidden_sizes
        ).to(self.device)
        self.target_net = MLPQNetwork(
            self.obs_dim, self.action_size, self.hidden_sizes
        ).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.replay_buffer = ReplayBuffer(
            self.replay_buffer_size,
            self.obs_dim,
            1,
            action_dtype=np.int64,
            rng=self._rng,
        )
        self._episodes_trained = 0

    def get_action(self, state) -> int:
        with torch.no_grad():
            s = torch.as_tensor(
                np.asarray(state, dtype=np.float32), device=self.device
            ).unsqueeze(0)
            return int(self.policy_net(s).argmax(dim=1).item())

    def _epsilon_greedy_action(self, state) -> int:
        if self._rng.random() < self.epsilon:
            return int(self._rng.integers(0, self.action_size))
        return self.get_action(state)

    def _optimize(self) -> float | None:
        if len(self.replay_buffer) < self.batch_size:
            return None

        obs, actions, rewards, next_obs, dones = self.replay_buffer.sample(
            self.batch_size
        )
        obs_t = torch.as_tensor(obs, device=self.device)
        action_t = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        reward_t = torch.as_tensor(rewards, device=self.device)
        next_obs_t = torch.as_tensor(next_obs, device=self.device)
        done_t = torch.as_tensor(dones, device=self.device)

        q_values = self.policy_net(obs_t).gather(1, action_t).squeeze(1)
        with torch.no_grad():
            next_q = self.target_net(next_obs_t).max(dim=1).values
            td_target = reward_t + self.gamma * next_q * (1 - done_t)

        loss = nn.functional.mse_loss(q_values, td_target)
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
                # Bootstrap past truncation: only a true terminal stops the return.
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
        return TrainResult(
            episode_rewards=episode_rewards,
            episode_steps=episode_steps,
            training_time=time.monotonic() - start,
            episode_losses=episode_losses,
            episode_epsilons=episode_epsilons,
        )

    def test(self, episodes: int) -> TestResult:
        episode_rewards: list[float] = []
        episode_steps: list[int] = []

        for _ in range(episodes):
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

        # No step-level ANSI records for Swimmer: visualisation is via video.
        return TestResult(
            episode_rewards=episode_rewards,
            episode_steps=episode_steps,
            episode_records=[],
        )

    def save(self, path: Path) -> None:
        arrays: dict[str, Any] = {}
        for key, param in self.policy_net.state_dict().items():
            arrays[f"policy_{key.replace('.', '__')}"] = param.cpu().numpy()
        for key, param in self.target_net.state_dict().items():
            arrays[f"target_{key.replace('.', '__')}"] = param.cpu().numpy()

        save_model(
            path,
            agent_name="swimmer-dqn",
            seed=self.seed,
            hyperparams={**self.config.hyperparams, "hidden_sizes": self.hidden_sizes},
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
        self.policy_net = MLPQNetwork(self.obs_dim, self.action_size, hidden_sizes).to(
            self.device
        )
        self.target_net = MLPQNetwork(self.obs_dim, self.action_size, hidden_sizes).to(
            self.device
        )

        policy_sd, target_sd = {}, {}
        for key, value in data.items():
            if key.startswith("policy_"):
                policy_sd[key[len("policy_") :].replace("__", ".")] = torch.from_numpy(
                    value
                ).to(self.device)
            elif key.startswith("target_"):
                target_sd[key[len("target_") :].replace("__", ".")] = torch.from_numpy(
                    value
                ).to(self.device)
        self.policy_net.load_state_dict(policy_sd)
        self.target_net.load_state_dict(target_sd)
        self.target_net.eval()
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
