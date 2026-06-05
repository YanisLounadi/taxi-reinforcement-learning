"""TD3 (Twin Delayed DDPG) for continuous Swimmer control.

Comparison baseline for the discretised DQN: an actor-critic method built for
continuous action spaces. Implements the three TD3 tricks — clipped double-Q,
target policy smoothing, and delayed policy updates. Reuses taxi_driver's
BaseAgent registry, metrics and serialization conventions.
"""

from __future__ import annotations

import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from swimmer.networks import Actor, Critic
from swimmer.normalize import RunningMeanStd
from swimmer.replay import ReplayBuffer
from taxi_driver.agents.base import BaseAgent
from taxi_driver.core.callbacks import EpisodeMetrics, OnEpisodeCallback
from taxi_driver.core.config import AgentConfig
from taxi_driver.core.metrics import TestResult, TrainResult
from taxi_driver.core.serialization import load_model, save_model


class SwimmerTD3Agent(BaseAgent, name="swimmer-td3"):
    """TD3 agent for the native continuous Swimmer action space."""

    def __init__(self, env, config: AgentConfig) -> None:
        super().__init__(env, config)
        hp = config.hyperparams
        self.obs_dim = int(np.prod(env.observation_space.shape))
        self.action_dim = int(np.prod(env.action_space.shape))
        self.max_action = float(env.action_space.high[0])

        self.lr = hp.get("lr", 3e-4)
        # Swimmer needs a long effective horizon: gamma=0.99 (~100-step horizon)
        # plateaus the swimmer near a feeble crawl. 0.9999 is the documented
        # value for this env (rl-baselines3-zoo / CleanRL).
        self.gamma = hp.get("gamma", 0.9999)
        self.tau = hp.get("tau", 0.005)
        self.batch_size = hp.get("batch_size", 256)
        self.replay_buffer_size = hp.get("replay_buffer_size", 1_000_000)
        self.policy_noise = hp.get("policy_noise", 0.2)
        self.noise_clip = hp.get("noise_clip", 0.5)
        self.policy_delay = hp.get("policy_delay", 2)
        self.exploration_noise = hp.get("exploration_noise", 0.1)
        # Long warmup of random actions before the actor takes over — a short
        # warmup lets the critic mislead the actor into a saturated collapse.
        self.start_steps = hp.get("start_steps", 25_000)
        self.hidden_sizes: list[int] = hp.get("hidden_sizes", [256, 256])
        # Observation normalisation keeps the actor's tanh out of saturation
        # (Swimmer velocities are unbounded).
        self.normalize_obs = hp.get("normalize_obs", True)
        self.obs_rms = RunningMeanStd((self.obs_dim,))

        self._rng = np.random.default_rng(config.seed)
        torch.manual_seed(config.seed)
        # Single thread: small MLPs make OpenMP oversubscription a net loss and
        # a source of pathological slowdown under system load.
        torch.set_num_threads(1)
        self.device = torch.device("cpu")

        self.actor = Actor(self.obs_dim, self.action_dim, self.hidden_sizes).to(
            self.device
        )
        self.actor_target = deepcopy(self.actor)
        self.critic1 = Critic(self.obs_dim, self.action_dim, self.hidden_sizes).to(
            self.device
        )
        self.critic2 = Critic(self.obs_dim, self.action_dim, self.hidden_sizes).to(
            self.device
        )
        self.critic1_target = deepcopy(self.critic1)
        self.critic2_target = deepcopy(self.critic2)

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=self.lr)
        self.critic_opt = optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=self.lr,
        )
        self.replay_buffer = ReplayBuffer(
            self.replay_buffer_size,
            self.obs_dim,
            self.action_dim,
            action_dtype=np.float32,
            rng=self._rng,
        )
        self._total_steps = 0
        self._updates = 0
        self._episodes_trained = 0

    def _norm(self, obs: np.ndarray) -> np.ndarray:
        if self.normalize_obs:
            return self.obs_rms.normalize(obs)
        return np.asarray(obs, dtype=np.float32)

    def get_action(self, state) -> np.ndarray:
        """Deterministic (greedy) action from the actor — used at test time."""
        with torch.no_grad():
            s = torch.as_tensor(self._norm(state), device=self.device).unsqueeze(0)
            return self.actor(s).squeeze(0).cpu().numpy()

    def _explore_action(self, state) -> np.ndarray:
        if self._total_steps < self.start_steps:
            return self._rng.uniform(
                -self.max_action, self.max_action, size=self.action_dim
            ).astype(np.float32)
        action = self.get_action(state)
        noise = self._rng.normal(
            0.0, self.max_action * self.exploration_noise, size=self.action_dim
        )
        return np.clip(action + noise, -self.max_action, self.max_action).astype(
            np.float32
        )

    def _soft_update(self, net: nn.Module, target: nn.Module) -> None:
        for p, tp in zip(net.parameters(), target.parameters(), strict=True):
            tp.data.mul_(1 - self.tau).add_(self.tau * p.data)

    def _optimize(self) -> float | None:
        if len(self.replay_buffer) < self.batch_size:
            return None

        obs, actions, rewards, next_obs, dones = self.replay_buffer.sample(
            self.batch_size
        )
        # Buffer holds raw observations; normalise at sample time so stats can
        # keep updating during training.
        obs_t = torch.as_tensor(self._norm(obs), device=self.device)
        action_t = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        reward_t = torch.as_tensor(rewards, device=self.device)
        next_obs_t = torch.as_tensor(self._norm(next_obs), device=self.device)
        done_t = torch.as_tensor(dones, device=self.device)

        with torch.no_grad():
            # Target policy smoothing: noisy, clipped target action.
            noise = (torch.randn_like(action_t) * self.policy_noise).clamp(
                -self.noise_clip, self.noise_clip
            )
            next_action = (self.actor_target(next_obs_t) + noise).clamp(
                -self.max_action, self.max_action
            )
            # Clipped double-Q.
            target_q = torch.min(
                self.critic1_target(next_obs_t, next_action),
                self.critic2_target(next_obs_t, next_action),
            )
            target_q = reward_t + self.gamma * target_q * (1 - done_t)

        current_q1 = self.critic1(obs_t, action_t)
        current_q2 = self.critic2(obs_t, action_t)
        critic_loss = nn.functional.mse_loss(
            current_q1, target_q
        ) + nn.functional.mse_loss(current_q2, target_q)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()
        self._updates += 1

        # Delayed policy & target updates.
        if self._updates % self.policy_delay == 0:
            actor_loss = -self.critic1(obs_t, self.actor(obs_t)).mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()
            self._soft_update(self.actor, self.actor_target)
            self._soft_update(self.critic1, self.critic1_target)
            self._soft_update(self.critic2, self.critic2_target)

        return float(critic_loss.item())

    def train(
        self, episodes: int, on_episode: OnEpisodeCallback | None = None
    ) -> TrainResult:
        episode_rewards: list[float] = []
        episode_steps: list[int] = []
        episode_losses: list[float] = []
        start = time.monotonic()

        for ep in range(episodes):
            state, _ = self.env.reset()
            total_reward = 0.0
            steps = 0
            terminated = truncated = False
            ep_losses: list[float] = []

            while not terminated and not truncated:
                if self.normalize_obs:
                    self.obs_rms.update(state)
                action = self._explore_action(state)
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                self.replay_buffer.push(
                    state, action, float(reward), next_state, terminated
                )
                loss = self._optimize()
                if loss is not None:
                    ep_losses.append(loss)

                total_reward += float(reward)
                steps += 1
                self._total_steps += 1
                state = next_state

            episode_rewards.append(total_reward)
            episode_steps.append(steps)
            ep_mean_loss = sum(ep_losses) / len(ep_losses) if ep_losses else 0.0
            episode_losses.append(ep_mean_loss)

            if on_episode is not None:
                on_episode(
                    EpisodeMetrics(
                        episode=ep + 1,
                        reward=total_reward,
                        steps=steps,
                        epsilon=0.0,  # TD3 has no epsilon; kept for callback shape
                        loss=ep_mean_loss,
                    )
                )

        self._episodes_trained += episodes
        return TrainResult(
            episode_rewards=episode_rewards,
            episode_steps=episode_steps,
            training_time=time.monotonic() - start,
            episode_losses=episode_losses,
            episode_epsilons=[],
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
        return TestResult(
            episode_rewards=episode_rewards,
            episode_steps=episode_steps,
            episode_records=[],
        )

    def save(self, path: Path) -> None:
        arrays: dict[str, Any] = {}
        nets = {
            "actor": self.actor,
            "critic1": self.critic1,
            "critic2": self.critic2,
        }
        for prefix, net in nets.items():
            for key, param in net.state_dict().items():
                arrays[f"{prefix}_{key.replace('.', '__')}"] = param.cpu().numpy()
        arrays.update(self.obs_rms.state())  # persist normalisation stats
        save_model(
            path,
            agent_name="swimmer-td3",
            seed=self.seed,
            hyperparams={**self.config.hyperparams, "hidden_sizes": self.hidden_sizes},
            episodes_trained=self._episodes_trained,
            **arrays,
        )

    def load(self, path: Path) -> None:
        data = load_model(path)
        metadata = data["_metadata"]
        self._episodes_trained = metadata.get("episodes_trained", 0)
        nets = {
            "actor": self.actor,
            "critic1": self.critic1,
            "critic2": self.critic2,
        }
        state_dicts: dict[str, dict] = {p: {} for p in nets}
        for key, value in data.items():
            for prefix in nets:
                tag = f"{prefix}_"
                if key.startswith(tag):
                    real = key[len(tag) :].replace("__", ".")
                    state_dicts[prefix][real] = torch.from_numpy(value).to(self.device)
                    break
        for prefix, net in nets.items():
            net.load_state_dict(state_dicts[prefix])
        self.obs_rms.load_state(data)  # restore normalisation stats
        self.actor_target = deepcopy(self.actor)
        self.critic1_target = deepcopy(self.critic1)
        self.critic2_target = deepcopy(self.critic2)
