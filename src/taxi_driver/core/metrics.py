from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EpisodeRecord:
    """Step-by-step record of a single episode."""

    steps: list[tuple[int, int, float, int]]  # (state, action, reward, next_state)
    total_reward: float
    step_count: int
    success: bool


@dataclass
class TrainResult:
    """Returned by BaseAgent.train()."""

    episode_rewards: list[float]
    episode_steps: list[int]
    training_time: float
    episode_losses: list[float] = field(default_factory=list)
    episode_epsilons: list[float] = field(default_factory=list)

    @property
    def mean_reward(self) -> float:
        return sum(self.episode_rewards) / len(self.episode_rewards)

    @property
    def mean_steps(self) -> float:
        return sum(self.episode_steps) / len(self.episode_steps)

    @property
    def success_rate(self) -> float:
        return sum(1 for r in self.episode_rewards if r > 0) / len(self.episode_rewards)


@dataclass
class TestResult:
    """Returned by BaseAgent.test()."""

    episode_rewards: list[float]
    episode_steps: list[int]
    episode_records: list[EpisodeRecord]

    @property
    def mean_reward(self) -> float:
        return sum(self.episode_rewards) / len(self.episode_rewards)

    @property
    def mean_steps(self) -> float:
        return sum(self.episode_steps) / len(self.episode_steps)

    @property
    def success_rate(self) -> float:
        return sum(1 for r in self.episode_rewards if r > 0) / len(self.episode_rewards)


@dataclass
class MetricsCollector:
    """Aggregates results across agents for benchmark comparison."""

    results: dict[str, dict[str, TrainResult | TestResult]] = field(
        default_factory=dict
    )

    def record(
        self, agent_name: str, phase: str, result: TrainResult | TestResult
    ) -> None:
        if agent_name not in self.results:
            self.results[agent_name] = {}
        self.results[agent_name][phase] = result

    def summary_table(self) -> dict[str, dict[str, float]]:
        table: dict[str, dict[str, float]] = {}
        for agent_name, phases in self.results.items():
            entry: dict[str, float] = {}
            if "test" in phases:
                test = phases["test"]
                entry["mean_reward"] = test.mean_reward
                entry["mean_steps"] = test.mean_steps
                entry["success_rate"] = test.success_rate
            if "train" in phases and isinstance(phases["train"], TrainResult):
                entry["training_time"] = phases["train"].training_time
            table[agent_name] = entry
        return table
