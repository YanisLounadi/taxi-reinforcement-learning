from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentConfig:
    """Immutable configuration passed to every agent at construction."""

    seed: int = 42
    hyperparams: dict[str, Any] = field(default_factory=dict)
