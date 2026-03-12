from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(slots=True)
class EpisodeMetrics:
    """Metrics for a single completed training episode."""

    episode: int  # 1-based episode number within this train() call
    reward: float
    steps: int
    epsilon: float
    loss: float | None  # None for tabular agents


OnEpisodeCallback = Callable[[EpisodeMetrics], None]
