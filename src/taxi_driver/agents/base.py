from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import gymnasium as gym

from taxi_driver.core.callbacks import OnEpisodeCallback
from taxi_driver.core.config import AgentConfig
from taxi_driver.core.defaults import EVAL_SEED_OFFSET
from taxi_driver.core.metrics import EpisodeRecord, TestResult, TrainResult


class BaseAgent(ABC):
    """Abstract base class for all RL agents.

    Register subclasses with: class MyAgent(BaseAgent, name="myagent")
    """

    _registry: dict[str, type[BaseAgent]] = {}

    def __init_subclass__(cls, *, name: str | None = None, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        if name is not None:
            if name in BaseAgent._registry:
                raise ValueError(
                    f"Agent name '{name}' is already registered "
                    f"by {BaseAgent._registry[name].__name__}"
                )
            BaseAgent._registry[name] = cls
            cls._agent_name = name

    def __init__(self, env: gym.Env, config: AgentConfig) -> None:
        self.env = env
        self.config = config
        self.seed = config.seed
        self.eval_seed = (
            config.eval_seed
            if config.eval_seed is not None
            else config.seed + EVAL_SEED_OFFSET
        )

    @abstractmethod
    def train(
        self, episodes: int, on_episode: OnEpisodeCallback | None = None
    ) -> TrainResult: ...

    @abstractmethod
    def get_action(self, state: int) -> int: ...

    def _play_greedy_episode(self, state: int) -> EpisodeRecord:
        """Play one episode from the env's current state with the greedy policy."""
        initial_state = state
        steps_list: list[tuple[int, int, float, int]] = []
        total_reward = 0.0
        terminated = truncated = False

        while not terminated and not truncated:
            action = self.get_action(state)
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            steps_list.append((state, action, float(reward), next_state))
            total_reward += float(reward)
            state = next_state

        return EpisodeRecord(
            steps=steps_list,
            total_reward=total_reward,
            step_count=len(steps_list),
            success=terminated,
            initial_state=initial_state,
        )

    def test(self, episodes: int) -> TestResult:
        """Evaluate the greedy policy on ``episodes`` sampled initial states.

        The env (and its action space) is re-seeded with ``eval_seed`` first,
        so the evaluated start states are the same regardless of how long the
        agent trained — evaluations stay comparable across configurations.
        """
        self.env.action_space.seed(self.eval_seed)
        records: list[EpisodeRecord] = []

        for ep in range(episodes):
            if ep == 0:
                state, _ = self.env.reset(seed=self.eval_seed)
            else:
                state, _ = self.env.reset()
            records.append(self._play_greedy_episode(state))

        return TestResult(
            episode_rewards=[r.total_reward for r in records],
            episode_steps=[r.step_count for r in records],
            episode_records=records,
        )

    def test_exhaustive(self) -> TestResult:
        """Evaluate the greedy policy once from every valid Taxi-v3 start state.

        Covers all 300 initial states exactly once (no sampling bias), by
        resetting then forcing the underlying env state.
        """
        from taxi_driver.env.wrapper import valid_initial_states

        self.env.action_space.seed(self.eval_seed)
        records: list[EpisodeRecord] = []

        for initial_state in valid_initial_states():
            self.env.reset(seed=self.eval_seed)
            self.env.unwrapped.s = initial_state
            self.env.unwrapped.lastaction = None
            records.append(self._play_greedy_episode(initial_state))

        return TestResult(
            episode_rewards=[r.total_reward for r in records],
            episode_steps=[r.step_count for r in records],
            episode_records=records,
            eval_mode="exhaustive",
        )

    @abstractmethod
    def save(self, path: Path) -> None: ...

    @abstractmethod
    def load(self, path: Path) -> None: ...

    @classmethod
    def get_agent_class(cls, name: str) -> type[BaseAgent]:
        if name not in cls._registry:
            available = ", ".join(sorted(cls._registry.keys()))
            raise ValueError(f"Unknown agent '{name}'. Available agents: {available}")
        return cls._registry[name]

    @classmethod
    def available_agents(cls) -> list[str]:
        return sorted(cls._registry.keys())
