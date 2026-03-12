from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import gymnasium as gym

from taxi_driver.core.callbacks import OnEpisodeCallback
from taxi_driver.core.config import AgentConfig
from taxi_driver.core.metrics import TestResult, TrainResult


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

    @abstractmethod
    def train(
        self, episodes: int, on_episode: OnEpisodeCallback | None = None
    ) -> TrainResult: ...

    @abstractmethod
    def test(self, episodes: int) -> TestResult: ...

    @abstractmethod
    def get_action(self, state: int) -> int: ...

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
