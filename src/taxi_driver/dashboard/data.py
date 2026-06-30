"""Pure data loaders for benchmark run artifacts.

All functions return plain dicts; kept free of Streamlit imports so unit tests
can exercise them without a runtime session.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

DEFAULT_OUTPUT_DIR = Path("benchmark_output")

AGENT_COLORS = {
    "random": "#999999",
    "montecarlo": "#27ae60",
    "sarsa": "#e67e22",
    "qlearning": "#2980b9",
    "dqn": "#8e44ad",
}


def output_dir() -> Path:
    import os

    return Path(os.environ.get("TAXI_DRIVER_OUTPUT_DIR", str(DEFAULT_OUTPUT_DIR)))


def load_index(base: Path | None = None) -> list[dict]:
    """Return the list of runs from index.json, newest first. Empty if missing."""
    base = base or output_dir()
    path = base / "index.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return []
    runs = data.get("runs", [])
    runs.sort(key=lambda r: r.get("started_at") or "", reverse=True)
    return runs


def load_manifest(run_id: str, base: Path | None = None) -> dict | None:
    base = base or output_dir()
    path = base / "runs" / run_id / "manifest.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def load_results(run_id: str, base: Path | None = None) -> dict | None:
    base = base or output_dir()
    path = base / "runs" / run_id / "results.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def load_timeseries(run_id: str, base: Path | None = None) -> dict | None:
    """Load per-episode training arrays from timeseries.json.

    Returns None for runs produced before this artifact existed.
    """
    base = base or output_dir()
    path = base / "runs" / run_id / "timeseries.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def load_sweep(run_id: str, base: Path | None = None) -> dict | None:
    """Load sweep.json for a hyperparameter-sweep run. None if absent."""
    base = base or output_dir()
    path = base / "runs" / run_id / "sweep.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


DEPOT_NAMES = ["R", "G", "Y", "B", "in taxi"]


def exhaustive_state_table(agent_timeseries: dict[str, dict]) -> list[dict]:
    """Aggregate exhaustive-eval results per initial state, across seeds.

    *agent_timeseries* is timeseries[agent] ({seed: arrays}). Returns one row
    per initial state with decoded coordinates, success rate over seeds and
    mean steps — empty list when the run has no exhaustive test arrays.
    """
    from taxi_driver.env.wrapper import decode_state

    per_state: dict[int, dict[str, list]] = {}
    for arrays in agent_timeseries.values():
        states = arrays.get("test_initial_states") or []
        successes = arrays.get("test_episode_successes") or []
        steps = arrays.get("test_episode_steps") or []
        for state, success, n_steps in zip(states, successes, steps):
            if state is None:
                return []  # sampled-mode run: states were not controlled
            entry = per_state.setdefault(state, {"successes": [], "steps": []})
            entry["successes"].append(bool(success))
            entry["steps"].append(n_steps)

    rows = []
    for state in sorted(per_state):
        entry = per_state[state]
        row, col, pass_loc, dest = decode_state(state)
        rows.append(
            {
                "state": state,
                "row": row,
                "col": col,
                "passenger": DEPOT_NAMES[pass_loc],
                "destination": DEPOT_NAMES[dest],
                "success_rate": sum(entry["successes"]) / len(entry["successes"]),
                "mean_steps": sum(entry["steps"]) / len(entry["steps"]),
                "n_seeds": len(entry["successes"]),
            }
        )
    return rows


@lru_cache(maxsize=8)
def agent_defaults(agent_name: str) -> dict:
    """Return the effective hyperparameters of a freshly-instantiated agent.

    Reads the ``hp.get(key, default)`` fallbacks in the agent's ``__init__``
    by instantiating it on a disposable env — no parallel copy of default
    values to maintain.
    """
    import taxi_driver.agents  # noqa: F401 — populate registry
    from taxi_driver.agents.base import BaseAgent
    from taxi_driver.core.config import AgentConfig
    from taxi_driver.core.defaults import DEFAULT_SEED, snapshot_hyperparams
    from taxi_driver.env.wrapper import create_env

    env = create_env(seed=DEFAULT_SEED)
    try:
        agent_cls = BaseAgent.get_agent_class(agent_name)
        agent = agent_cls(env, AgentConfig(seed=DEFAULT_SEED))
        return snapshot_hyperparams(agent)
    finally:
        env.close()


def available_agents(manifest: dict) -> list[str]:
    return list(manifest.get("agents", []))


def seeds_of(manifest: dict) -> list[int]:
    return [int(s) for s in manifest.get("seeds", [])]


def sample_efficiency(
    rewards: list[float], threshold_ratio: float = 0.95
) -> int | None:
    """Return the episode index at which a rolling mean first reaches
    ``threshold_ratio * final_mean``.

    ``final_mean`` is the mean of the last 10% of episodes. Returns None if
    the threshold is never reached (e.g. non-learning agent with final <= 0).
    """
    if not rewards:
        return None
    n = len(rewards)
    tail = max(1, n // 10)
    final = sum(rewards[-tail:]) / tail
    if final <= 0:
        return None
    target = threshold_ratio * final
    window = max(1, n // 50)
    buffer: list[float] = []
    for i, r in enumerate(rewards):
        buffer.append(r)
        if len(buffer) > window:
            buffer.pop(0)
        if sum(buffer) / len(buffer) >= target:
            return i + 1
    return None


def headline_table(runs: list[dict]) -> list[dict]:
    """Flatten index entries into rows suitable for a DataFrame."""
    rows = []
    for r in runs:
        row = {
            "run_id": r.get("run_id"),
            "started_at": r.get("started_at"),
            "duration_s": r.get("duration_s"),
            "n_seeds": len(r.get("seeds", [])),
            "train_episodes": r.get("train_episodes"),
            "git_sha": (r.get("git_sha") or "")[:7],
            "agents": ",".join(r.get("agents", [])),
        }
        headline = r.get("headline", {})
        for agent, metrics in headline.items():
            row[f"{agent}_reward"] = metrics.get("mean_reward")
            row[f"{agent}_success"] = metrics.get("success_rate")
        rows.append(row)
    return rows


def manifest_diff(manifests: list[dict]) -> dict[str, list]:
    """Return the keys whose values differ across manifests.

    Each value is a list with one entry per manifest (in the order given).
    Only meta fields and hyperparams_used are diffed (git sha is always shown).
    """
    keys_meta = [
        "train_episodes",
        "test_episodes",
        "seeds",
        "agents",
    ]
    diff: dict[str, list] = {}
    for k in keys_meta:
        values = [m.get(k) for m in manifests]
        if len({json.dumps(v, sort_keys=True) for v in values}) > 1:
            diff[k] = values

    # git
    git_shas = [(m.get("git") or {}).get("short_sha") for m in manifests]
    if len(set(git_shas)) > 1:
        diff["git.short_sha"] = git_shas

    # hyperparams per agent
    all_agents: set[str] = set()
    for m in manifests:
        all_agents.update((m.get("hyperparams_used") or {}).keys())
    for agent in sorted(all_agents):
        hps_sets: dict[str, list] = {}
        for m in manifests:
            agent_hp = (m.get("hyperparams_used") or {}).get(agent, {})
            for k, v in agent_hp.items():
                hps_sets.setdefault(k, []).append(v)
            for k in hps_sets:
                if k not in agent_hp:
                    hps_sets[k].append(None)
        for k, values in hps_sets.items():
            # pad to manifest count
            while len(values) < len(manifests):
                values.append(None)
            if len({json.dumps(v, sort_keys=True) for v in values}) > 1:
                diff[f"hp.{agent}.{k}"] = values
    return diff
