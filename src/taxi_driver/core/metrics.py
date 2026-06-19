from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EpisodeRecord:
    """Step-by-step record of a single episode."""

    steps: list[tuple[int, int, float, int]]  # (state, action, reward, next_state)
    total_reward: float
    step_count: int
    # True iff the episode terminated (passenger delivered). A slow but
    # successful delivery has a negative net reward, so reward > 0 is NOT a
    # valid success criterion.
    success: bool
    initial_state: int | None = None


@dataclass
class TrainResult:
    """Returned by BaseAgent.train().

    Training metrics mix exploration (epsilon-greedy) with exploitation: they
    diagnose convergence but are NOT performance KPIs — use TestResult for that.
    """

    episode_rewards: list[float]
    episode_steps: list[int]
    training_time: float
    # None entries mark episodes where no optimizer step happened (e.g. DQN
    # before the replay buffer holds a full batch).
    episode_losses: list[float | None] = field(default_factory=list)
    episode_epsilons: list[float] = field(default_factory=list)
    episode_successes: list[bool] = field(default_factory=list)

    @property
    def mean_reward(self) -> float:
        return sum(self.episode_rewards) / len(self.episode_rewards)

    @property
    def mean_steps(self) -> float:
        return sum(self.episode_steps) / len(self.episode_steps)

    @property
    def success_rate(self) -> float:
        if self.episode_successes:
            return sum(self.episode_successes) / len(self.episode_successes)
        # Legacy fallback for results recorded without termination flags.
        return sum(1 for r in self.episode_rewards if r > 0) / len(self.episode_rewards)


@dataclass
class TestResult:
    """Returned by BaseAgent.test() / test_exhaustive()."""

    episode_rewards: list[float]
    episode_steps: list[int]
    episode_records: list[EpisodeRecord]
    eval_mode: str = "sampled"

    @property
    def episode_successes(self) -> list[bool]:
        return [r.success for r in self.episode_records]

    @property
    def mean_reward(self) -> float:
        return sum(self.episode_rewards) / len(self.episode_rewards)

    @property
    def mean_steps(self) -> float:
        return sum(self.episode_steps) / len(self.episode_steps)

    @property
    def success_rate(self) -> float:
        """Fraction of episodes where the passenger was actually delivered."""
        successes = self.episode_successes
        return sum(successes) / len(successes)

    @property
    def positive_reward_rate(self) -> float:
        """Fraction of episodes with net reward > 0 (delivered in < ~20 steps).

        Stricter than success_rate; kept for continuity with earlier runs that
        used it (incorrectly) as the success criterion.
        """
        return sum(1 for r in self.episode_rewards if r > 0) / len(self.episode_rewards)

    @property
    def mean_steps_success(self) -> float | None:
        """Mean steps over successful episodes only (None if no success).

        mean_steps alone is inflated by truncated episodes (200-step TimeLimit),
        which dominate for weak agents.
        """
        steps = [r.step_count for r in self.episode_records if r.success]
        if not steps:
            return None
        return sum(steps) / len(steps)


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
