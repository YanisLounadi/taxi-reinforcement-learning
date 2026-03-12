from __future__ import annotations

import gymnasium as gym


def create_env(render_mode: str | None = None, seed: int | None = None) -> gym.Env:
    """Create and return a Gymnasium Taxi-v3 environment."""
    env = gym.make("Taxi-v3", render_mode=render_mode)
    if seed is not None:
        env.reset(seed=seed)
    return env
