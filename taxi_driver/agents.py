"""Model-free episodic agents for Taxi-v3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class AgentHyperParams:
    learning_rate: float = 0.1
    discount_factor: float = 0.95
    epsilon: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    optimistic_init: float = 0.0
    hidden_size: int = 64
    batch_size: int = 64
    replay_capacity: int = 10_000
    target_update_interval: int = 250
    warmup_steps: int = 200
    train_every: int = 4
    gradient_clip: float = 5.0


class BaseAgent:
    name = "base"

    def __init__(self, state_count: int, action_count: int, seed: Optional[int] = None):
        self.state_count = int(state_count)
        self.action_count = int(action_count)
        self.rng = np.random.default_rng(seed)

    def select_action(self, state: int, explore: bool = True) -> int:
        raise NotImplementedError

    def learn(self, state: int, action: int, reward: float, next_state: int, done: bool, next_action=None):
        return None

    def finish_episode(self):
        return None


class RandomAgent(BaseAgent):
    name = "random"

    def select_action(self, state: int, explore: bool = True) -> int:
        return int(self.rng.integers(self.action_count))


class TabularAgent(BaseAgent):
    name = "tabular"

    def __init__(
        self,
        state_count: int,
        action_count: int,
        hyperparams: AgentHyperParams,
        seed: Optional[int] = None,
    ):
        super().__init__(state_count, action_count, seed=seed)
        self.hyperparams = hyperparams
        self.epsilon = float(hyperparams.epsilon)
        self.q_table = np.full(
            (self.state_count, self.action_count),
            float(hyperparams.optimistic_init),
            dtype=np.float64,
        )

    def select_action(self, state: int, explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.action_count))
        action_values = self.q_table[int(state)]
        max_value = np.max(action_values)
        best_actions = np.flatnonzero(action_values == max_value)
        return int(self.rng.choice(best_actions))

    def finish_episode(self):
        self.epsilon = max(
            float(self.hyperparams.epsilon_min),
            self.epsilon * float(self.hyperparams.epsilon_decay),
        )

    @property
    def learned_state_count(self) -> int:
        return int(np.count_nonzero(np.any(np.abs(self.q_table) > 1e-12, axis=1)))


class QLearningAgent(TabularAgent):
    name = "q_learning"

    def learn(self, state: int, action: int, reward: float, next_state: int, done: bool, next_action=None):
        old_value = self.q_table[int(state), int(action)]
        future = 0.0 if done else np.max(self.q_table[int(next_state)])
        target = reward + self.hyperparams.discount_factor * future
        self.q_table[int(state), int(action)] = old_value + self.hyperparams.learning_rate * (target - old_value)


class SarsaAgent(TabularAgent):
    name = "sarsa"

    def learn(self, state: int, action: int, reward: float, next_state: int, done: bool, next_action=None):
        old_value = self.q_table[int(state), int(action)]
        future = 0.0 if done or next_action is None else self.q_table[int(next_state), int(next_action)]
        target = reward + self.hyperparams.discount_factor * future
        self.q_table[int(state), int(action)] = old_value + self.hyperparams.learning_rate * (target - old_value)


class ReplayBuffer:
    def __init__(self, capacity: int, rng: np.random.Generator):
        self.capacity = max(1, int(capacity))
        self.rng = rng
        self.states = np.zeros(self.capacity, dtype=np.int64)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float64)
        self.next_states = np.zeros(self.capacity, dtype=np.int64)
        self.dones = np.zeros(self.capacity, dtype=np.float64)
        self.position = 0
        self.size = 0

    def push(self, state: int, action: int, reward: float, next_state: int, done: bool):
        self.states[self.position] = int(state)
        self.actions[self.position] = int(action)
        self.rewards[self.position] = float(reward)
        self.next_states[self.position] = int(next_state)
        self.dones[self.position] = float(done)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        indexes = self.rng.choice(self.size, size=int(batch_size), replace=False)
        return (
            self.states[indexes],
            self.actions[indexes],
            self.rewards[indexes],
            self.next_states[indexes],
            self.dones[indexes],
        )

    def __len__(self) -> int:
        return self.size


class DeepQLearningAgent(BaseAgent):
    """Small DQN agent with a one-hot Taxi state encoder and one hidden layer."""

    name = "deep_q_learning"

    def __init__(
        self,
        state_count: int,
        action_count: int,
        hyperparams: AgentHyperParams,
        seed: Optional[int] = None,
    ):
        super().__init__(state_count, action_count, seed=seed)
        self.hyperparams = hyperparams
        self.epsilon = float(hyperparams.epsilon)
        self.hidden_size = max(4, int(hyperparams.hidden_size))
        self.replay = ReplayBuffer(int(hyperparams.replay_capacity), self.rng)
        self.batch_size = min(max(1, int(hyperparams.batch_size)), self.replay.capacity)
        self.total_steps = 0
        self.gradient_updates = 0
        self.last_loss = 0.0

        self.w1 = self.rng.normal(0.0, 0.08, size=(self.state_count, self.hidden_size))
        self.b1 = np.zeros(self.hidden_size, dtype=np.float64)
        self.w2 = self.rng.normal(0.0, np.sqrt(2.0 / self.hidden_size), size=(self.hidden_size, self.action_count))
        self.b2 = np.zeros(self.action_count, dtype=np.float64)
        self.sync_target()

    def sync_target(self):
        self.target_w1 = self.w1.copy()
        self.target_b1 = self.b1.copy()
        self.target_w2 = self.w2.copy()
        self.target_b2 = self.b2.copy()

    def _forward(self, states, target: bool = False, cache: bool = False):
        states = np.asarray(states, dtype=np.int64)
        if target:
            z1 = self.target_w1[states] + self.target_b1
            w2 = self.target_w2
            b2 = self.target_b2
        else:
            z1 = self.w1[states] + self.b1
            w2 = self.w2
            b2 = self.b2

        hidden = np.maximum(z1, 0.0)
        q_values = hidden @ w2 + b2
        if cache:
            return q_values, z1, hidden
        return q_values

    def select_action(self, state: int, explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.action_count))
        q_values = self._forward(np.array([state], dtype=np.int64))[0]
        max_value = np.max(q_values)
        best_actions = np.flatnonzero(q_values == max_value)
        return int(self.rng.choice(best_actions))

    def learn(self, state: int, action: int, reward: float, next_state: int, done: bool, next_action=None):
        self.replay.push(state, action, reward, next_state, done)
        self.total_steps += 1

        target_interval = max(1, int(self.hyperparams.target_update_interval))
        if self.total_steps % target_interval == 0:
            self.sync_target()

        if self.total_steps < int(self.hyperparams.warmup_steps):
            return None
        if len(self.replay) < self.batch_size:
            return None
        if self.total_steps % max(1, int(self.hyperparams.train_every)) != 0:
            return None

        self._learn_from_replay()

    def _learn_from_replay(self):
        states, actions, rewards, next_states, dones = self.replay.sample(self.batch_size)
        q_values, z1, hidden = self._forward(states, cache=True)
        next_q_values = self._forward(next_states, target=True)
        target_values = rewards + (1.0 - dones) * self.hyperparams.discount_factor * np.max(next_q_values, axis=1)

        batch_indexes = np.arange(self.batch_size)
        td_error = q_values[batch_indexes, actions] - target_values
        self.last_loss = float(np.mean(td_error**2))

        clipped_error = np.clip(
            td_error,
            -float(self.hyperparams.gradient_clip),
            float(self.hyperparams.gradient_clip),
        )
        dq = np.zeros_like(q_values)
        dq[batch_indexes, actions] = clipped_error / self.batch_size

        w2_before = self.w2.copy()
        grad_w2 = hidden.T @ dq
        grad_b2 = np.sum(dq, axis=0)
        grad_hidden = dq @ w2_before.T
        grad_z1 = grad_hidden * (z1 > 0.0)

        grad_w1 = np.zeros_like(self.w1)
        np.add.at(grad_w1, states, grad_z1)
        grad_b1 = np.sum(grad_z1, axis=0)

        lr = float(self.hyperparams.learning_rate)
        self.w2 -= lr * grad_w2
        self.b2 -= lr * grad_b2
        self.w1 -= lr * grad_w1
        self.b1 -= lr * grad_b1
        self.gradient_updates += 1

    def finish_episode(self):
        self.epsilon = max(
            float(self.hyperparams.epsilon_min),
            self.epsilon * float(self.hyperparams.epsilon_decay),
        )

    @property
    def learned_state_count(self) -> int:
        return int(np.unique(self.replay.states[: len(self.replay)]).size)


def build_agent(
    algorithm: str,
    state_count: int,
    action_count: int,
    hyperparams: Optional[AgentHyperParams] = None,
    seed: Optional[int] = None,
) -> BaseAgent:
    algorithm = algorithm.lower().strip()
    if algorithm in {"random", "bruteforce", "brute_force", "naive"}:
        return RandomAgent(state_count, action_count, seed=seed)

    hyperparams = hyperparams or AgentHyperParams()
    if algorithm in {"q_learning", "q-learning", "q"}:
        return QLearningAgent(state_count, action_count, hyperparams=hyperparams, seed=seed)
    if algorithm in {"sarsa", "on_policy"}:
        return SarsaAgent(state_count, action_count, hyperparams=hyperparams, seed=seed)
    if algorithm in {"deep_q_learning", "deep-q-learning", "dqn", "deep_q", "deepq"}:
        return DeepQLearningAgent(state_count, action_count, hyperparams=hyperparams, seed=seed)

    raise ValueError(f"Unsupported algorithm: {algorithm}")
