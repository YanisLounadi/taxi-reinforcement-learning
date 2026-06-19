from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentConfig:
    """Immutable configuration passed to every agent at construction."""

    seed: int = 42
    hyperparams: dict[str, Any] = field(default_factory=dict)
    # Seed used to re-seed the env at evaluation time, so test episodes are
    # reproducible and independent of training length. None derives it as
    # seed + EVAL_SEED_OFFSET (see core.defaults).
    eval_seed: int | None = None
