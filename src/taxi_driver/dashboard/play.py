"""Play one episode with a trained agent loaded from a saved model.

Generator-based so the dashboard can stream frames with a render delay.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

ACTION_NAMES = {
    0: "↓ South",
    1: "↑ North",
    2: "→ East",
    3: "← West",
    4: "⬇ Pickup",
    5: "⬆ Dropoff",
}

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def parse_model_filename(stem: str) -> tuple[str, int] | None:
    """Parse '{agent}_seed{N}' → (agent_name, seed). None on mismatch."""
    if "_seed" not in stem:
        return None
    agent, seed_str = stem.rsplit("_seed", 1)
    try:
        return agent, int(seed_str)
    except ValueError:
        return None


def play_episode(
    agent_name: str,
    model_path: Path,
    play_seed: int,
    max_steps: int = 200,
) -> Iterator[dict]:
    """Yield one record per step (includes the final terminal step).

    Each record: ``{step, action, reward, total_reward, frame, done,
    terminated, truncated}``. ``frame`` is an ANSI-stripped string of the
    env render.
    """
    import taxi_driver.agents  # noqa: F401 — populate registry
    from taxi_driver.agents.base import BaseAgent
    from taxi_driver.core.config import AgentConfig
    from taxi_driver.env.wrapper import create_env

    env = create_env(render_mode="ansi", seed=play_seed)
    try:
        agent_cls = BaseAgent.get_agent_class(agent_name)
        agent = agent_cls(env, AgentConfig(seed=play_seed))
        agent.load(model_path)

        state, _ = env.reset(seed=play_seed)
        total = 0.0
        done = False
        for step in range(max_steps):
            action = int(agent.get_action(state))
            next_state, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            frame = env.render()
            done = bool(terminated or truncated)
            yield {
                "step": step + 1,
                "action": action,
                "reward": float(reward),
                "total_reward": total,
                "frame": strip_ansi(frame) if isinstance(frame, str) else "",
                "done": done,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
            }
            if done:
                break
            state = next_state
    finally:
        env.close()
