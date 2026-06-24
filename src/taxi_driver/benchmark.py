"""Benchmark comparing Random / SARSA / Q-Learning / DQN on Taxi-v3.

Trains and tests each agent across multiple seeds, aggregates statistics,
and generates comparative plots + a JSON results file.

Usage:
    python -m taxi_driver.benchmark
    python -m taxi_driver.benchmark --seeds 42 123 --agents sarsa qlearning
"""

from __future__ import annotations

import argparse
import json
import platform as _platform
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from tqdm import tqdm

from taxi_driver.core.callbacks import EpisodeMetrics
from taxi_driver.core.defaults import (
    DEFAULT_AGENTS,
    DEFAULT_EVAL_MODE,
    DEFAULT_SEEDS,
    DEFAULT_TEST_EPISODES,
    DEFAULT_TRAIN_EPISODES,
    EVAL_MODES,
    snapshot_hyperparams,
)
from taxi_driver.core.metrics import TestResult, TrainResult
from taxi_driver.core.plotting import (
    plot_benchmark_comparison,
    plot_convergence_comparison,
    plot_training_progress_multiseed,
)
from taxi_driver.core.stats import ci95_ribbon
from taxi_driver.core.stats import stats as _stats

# ── result containers ────────────────────────────────────────────────────────


# Per-episode arrays live in timeseries.json, not results.json (kept small).
_TRAIN_ARRAY_KEYS = (
    "episode_rewards",
    "episode_steps",
    "episode_losses",
    "episode_epsilons",
    "episode_successes",
)
_TEST_ARRAY_KEYS = (
    "episode_rewards",
    "episode_steps",
    "episode_successes",
    "initial_states",
)


def _seed_result_dict(train: TrainResult, test: TestResult) -> dict:
    return {
        "train": {
            # Diagnostic metrics only: they include epsilon-greedy exploration
            # and must not be read as performance KPIs (see the test block).
            "mean_reward": train.mean_reward,
            "mean_steps": train.mean_steps,
            "success_rate": train.success_rate,
            "training_time": train.training_time,
            "episode_rewards": train.episode_rewards,
            "episode_steps": train.episode_steps,
            "episode_losses": train.episode_losses,
            "episode_epsilons": train.episode_epsilons,
            "episode_successes": train.episode_successes,
        },
        "test": {
            "mean_reward": test.mean_reward,
            "mean_steps": test.mean_steps,
            "success_rate": test.success_rate,
            "positive_reward_rate": test.positive_reward_rate,
            "mean_steps_success": test.mean_steps_success,
            "eval_mode": test.eval_mode,
            "n_episodes": len(test.episode_rewards),
            "episode_rewards": test.episode_rewards,
            "episode_steps": test.episode_steps,
            "episode_successes": test.episode_successes,
            "initial_states": [r.initial_state for r in test.episode_records],
        },
    }


# ── single seed runner ──────────────────────────────────────────────────────


def _run_single_seed(
    agent_name: str,
    seed: int,
    train_episodes: int,
    test_episodes: int,
    models_dir: Path,
    bar: tqdm,
    hyperparam_overrides: dict | None = None,
    eval_mode: str = DEFAULT_EVAL_MODE,
) -> tuple[int, dict, TrainResult, dict]:
    """Train and test a single agent+seed combination."""
    import taxi_driver.agents  # noqa: F401 — populate registry
    from taxi_driver.agents.base import BaseAgent
    from taxi_driver.core.config import AgentConfig
    from taxi_driver.env.wrapper import create_env

    env = create_env(seed=seed)
    config = AgentConfig(seed=seed, hyperparams=hyperparam_overrides or {})
    agent = BaseAgent.get_agent_class(agent_name)(env, config)
    hyperparams = snapshot_hyperparams(agent)

    recent: deque[float] = deque(maxlen=100)

    def on_episode(m: EpisodeMetrics) -> None:
        recent.append(m.reward)
        postfix: dict[str, str] = {
            "seed": str(seed),
            "reward": f"{sum(recent) / len(recent):.1f}",
        }
        if m.epsilon > 0:
            postfix["ε"] = f"{m.epsilon:.3f}"
        if m.loss is not None:
            postfix["loss"] = f"{m.loss:.4f}"
        bar.set_postfix(postfix, refresh=False)
        bar.update(1)

    train_result = agent.train(episodes=train_episodes, on_episode=on_episode)
    if eval_mode == "exhaustive":
        test_result = agent.test_exhaustive()
    else:
        test_result = agent.test(episodes=test_episodes)
    agent.save(models_dir / f"{agent_name}_seed{seed}.npz")
    env.close()
    return seed, _seed_result_dict(train_result, test_result), train_result, hyperparams


# ── core benchmark loop ─────────────────────────────────────────────────────


def _git_info() -> dict:
    """Capture git state for reproducibility. Returns all-None on non-git dirs."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True
            ).strip()
        )
        return {"sha": sha, "short_sha": sha[:7], "branch": branch, "dirty": dirty}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"sha": None, "short_sha": None, "branch": None, "dirty": False}


def _make_run_id(git: dict) -> str:
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    short = git.get("short_sha")
    return f"{ts}_{short}" if short else ts


def _allocate_run_dir(runs_dir: Path, run_id: str, explicit: bool) -> Path:
    """Create a fresh run directory.

    Raises FileExistsError on collision if ``explicit`` is True, else suffixes ``_N``.
    """
    candidate = runs_dir / run_id
    if not candidate.exists():
        candidate.mkdir()
        return candidate
    if explicit:
        raise FileExistsError(f"Run directory already exists: {candidate}")
    counter = 2
    while (runs_dir / f"{run_id}_{counter}").exists():
        counter += 1
    candidate = runs_dir / f"{run_id}_{counter}"
    candidate.mkdir()
    return candidate


def _rebuild_index(output_dir: Path) -> None:
    """Scan runs/*/manifest.json and (re)write output_dir/index.json."""
    runs_dir = output_dir / "runs"
    entries: list[dict] = []
    if runs_dir.exists():
        for run_dir in runs_dir.iterdir():
            manifest_path = run_dir / "manifest.json"
            if not manifest_path.exists():
                continue
            try:
                m = json.loads(manifest_path.read_text())
            except json.JSONDecodeError:
                continue
            entries.append(
                {
                    "run_id": m.get("run_id", run_dir.name),
                    "type": m.get("type", "benchmark"),
                    "started_at": m.get("started_at"),
                    "duration_s": m.get("duration_s"),
                    "agents": m.get("agents", []),
                    "seeds": m.get("seeds", []),
                    "train_episodes": m.get("train_episodes"),
                    "git_sha": (m.get("git") or {}).get("sha"),
                    "headline": m.get("headline", {}),
                }
            )
    entries.sort(key=lambda e: e.get("started_at") or "", reverse=True)
    (output_dir / "index.json").write_text(
        json.dumps({"runs": entries}, indent=2) + "\n"
    )


def _utc_now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def run_benchmark(
    agents: list[str],
    seeds: list[int],
    train_episodes: int,
    test_episodes: int,
    output_dir: Path,
    run_name: str | None = None,
    hyperparam_overrides: dict | None = None,
    eval_mode: str = DEFAULT_EVAL_MODE,
) -> dict:
    """Run the full benchmark and return the raw results dict."""
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = output_dir / "runs"
    runs_dir.mkdir(exist_ok=True)

    git = _git_info()
    run_id = run_name or _make_run_id(git)
    run_dir = _allocate_run_dir(runs_dir, run_id, explicit=run_name is not None)
    run_id = run_dir.name  # may have been suffixed

    models_dir = run_dir / "models"
    models_dir.mkdir()
    plots_dir = run_dir / "plots"
    plots_dir.mkdir()

    started_at = _utc_now_iso()
    start_mono = time.monotonic()
    print(f"Run ID: {run_id}  →  {run_dir}")

    results: dict[str, dict[int, dict]] = {}
    train_results: dict[str, dict[int, TrainResult]] = {}
    hyperparams_used: dict[str, dict] = {}

    for agent_name in agents:
        results[agent_name] = {}
        train_results[agent_name] = {}

        print(f"\n▸ {agent_name}")
        start = time.monotonic()

        total_ep = len(seeds) * train_episodes
        bar = tqdm(
            total=total_ep,
            desc=f"  {agent_name}",
            unit="ep",
            dynamic_ncols=True,
        )

        for idx, seed in enumerate(seeds):
            seed_val, result_dict, train_result, agent_hp = _run_single_seed(
                agent_name,
                seed,
                train_episodes,
                test_episodes,
                models_dir,
                bar,
                hyperparam_overrides=(hyperparam_overrides or {}).get(agent_name),
                eval_mode=eval_mode,
            )
            results[agent_name][seed_val] = result_dict
            train_results[agent_name][seed_val] = train_result
            if idx == 0:
                hyperparams_used[agent_name] = agent_hp

        bar.close()
        elapsed = time.monotonic() - start

        # Per-agent summary line (± sample std across seeds)
        rw = _stats([d["test"]["mean_reward"] for d in results[agent_name].values()])
        st = _stats([d["test"]["mean_steps"] for d in results[agent_name].values()])
        sr = _stats([d["test"]["success_rate"] for d in results[agent_name].values()])
        print(
            f"  reward={rw['mean']:.2f} ± {rw['std']:.1f}"
            f" | steps={st['mean']:.1f} ± {st['std']:.1f}"
            f" | success={sr['mean'] * 100:.1f}% ± {sr['std'] * 100:.1f}"
            f"  [{elapsed:.1f}s]"
        )

    # ── aggregate ────────────────────────────────────────────────────────
    summary = _aggregate(results, agents)

    # ── print table ──────────────────────────────────────────────────────
    _print_table(summary, agents)

    # ── save raw JSON ────────────────────────────────────────────────────
    _save_json(results, summary, run_dir / "results.json")
    _save_timeseries(results, run_dir / "timeseries.json")

    # ── generate plots ───────────────────────────────────────────────────
    _generate_plots(results, train_results, summary, agents, seeds, plots_dir)

    # ── manifest ─────────────────────────────────────────────────────────
    duration = time.monotonic() - start_mono
    manifest = {
        "run_id": run_id,
        "started_at": started_at,
        "ended_at": _utc_now_iso(),
        "duration_s": round(duration, 3),
        "cli_argv": sys.argv[1:],
        "git": git,
        "python": _platform.python_version(),
        "platform": _platform.platform(),
        "agents": agents,
        "seeds": seeds,
        "train_episodes": train_episodes,
        "test_episodes": test_episodes,
        "eval_mode": eval_mode,
        "hyperparams_used": hyperparams_used,
        "headline": {
            agent: {
                "mean_reward": summary[agent]["mean_reward"]["mean"],
                "mean_reward_std": summary[agent]["mean_reward"]["std"],
                "mean_reward_ci95": summary[agent]["mean_reward"]["ci95"],
                "success_rate": summary[agent]["success_rate"]["mean"],
                "training_time": summary[agent]["training_time"]["mean"],
            }
            for agent in agents
        },
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # ── index ────────────────────────────────────────────────────────────
    _rebuild_index(output_dir)

    print(f"\nRun artifacts → {run_dir}")
    return results


# ── aggregation ──────────────────────────────────────────────────────────────


def _aggregate(
    results: dict[str, dict[int, dict]], agents: list[str]
) -> dict[str, dict[str, dict[str, float]]]:
    """Return {agent: {metric: {mean, std, sem, ci95}}} across seeds."""
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for agent_name in agents:
        seeds_data = results[agent_name]
        rewards = [d["test"]["mean_reward"] for d in seeds_data.values()]
        steps = [d["test"]["mean_steps"] for d in seeds_data.values()]
        success = [d["test"]["success_rate"] for d in seeds_data.values()]
        train_time = [d["train"]["training_time"] for d in seeds_data.values()]
        summary[agent_name] = {
            "mean_reward": _stats(rewards),
            "mean_steps": _stats(steps),
            "success_rate": _stats(success),
            "training_time": _stats(train_time),
        }
    return summary


# ── table output ─────────────────────────────────────────────────────────────


def _print_table(
    summary: dict[str, dict[str, dict[str, float]]],
    agents: list[str],
) -> None:
    header = (
        f"{'Agent':<14} {'Mean Reward':>14} {'Mean Steps':>14} "
        f"{'Success Rate':>14} {'Training Time':>15}"
    )
    sep = "─" * len(header)
    print(f"\n{sep}")
    print(header)
    print(f"{'':<14} {'(± CI95 across seeds)':>14}")
    print(sep)
    for agent_name in agents:
        s = summary[agent_name]
        print(
            f"{agent_name:<14} "
            f"{s['mean_reward']['mean']:>7.1f} ± {s['mean_reward']['ci95']:<5.1f} "
            f"{s['mean_steps']['mean']:>7.1f} ± {s['mean_steps']['ci95']:<5.1f} "
            f"{s['success_rate']['mean'] * 100:>6.1f}%"
            f" ± {s['success_rate']['ci95'] * 100:<4.1f} "
            f"{s['training_time']['mean']:>7.1f}s"
            f" ± {s['training_time']['ci95']:<4.1f}"
        )
    print(sep)


# ── JSON serialization ──────────────────────────────────────────────────────


def _save_json(
    results: dict[str, dict[int, dict]],
    summary: dict[str, dict[str, dict[str, float]]],
    path: Path,
) -> None:
    # Convert int keys to str for JSON
    serializable: dict = {
        "per_seed": {
            agent: {
                str(seed): {
                    "test": {
                        k: v
                        for k, v in run["test"].items()
                        if k not in _TEST_ARRAY_KEYS
                    },
                    "train": {
                        k: v
                        for k, v in run["train"].items()
                        if k not in _TRAIN_ARRAY_KEYS
                    },
                }
                for seed, run in seeds.items()
            }
            for agent, seeds in results.items()
        },
        "summary": summary,
    }
    path.write_text(json.dumps(serializable, indent=2))
    print(f"\nResults saved to {path}")


def _save_timeseries(
    results: dict[str, dict[int, dict]],
    path: Path,
) -> None:
    """Persist the per-episode training arrays separately from results.json.

    Keeps results.json small and grep-friendly while letting the dashboard
    render convergence / epsilon / loss plots from on-disk state.
    """
    payload = {
        agent: {
            str(seed): {
                "episode_rewards": run["train"].get("episode_rewards", []),
                "episode_steps": run["train"].get("episode_steps", []),
                "episode_losses": run["train"].get("episode_losses", []),
                "episode_epsilons": run["train"].get("episode_epsilons", []),
                "episode_successes": run["train"].get("episode_successes", []),
                "test_episode_rewards": run["test"].get("episode_rewards", []),
                "test_episode_steps": run["test"].get("episode_steps", []),
                "test_episode_successes": run["test"].get("episode_successes", []),
                "test_initial_states": run["test"].get("initial_states", []),
            }
            for seed, run in seeds.items()
        }
        for agent, seeds in results.items()
    }
    path.write_text(json.dumps(payload))


# ── plots ────────────────────────────────────────────────────────────────────


def _generate_plots(
    results: dict[str, dict[int, dict]],
    train_results: dict[str, dict[int, TrainResult]],
    summary: dict[str, dict[str, dict[str, float]]],
    agents: list[str],
    seeds: list[int],
    plots_dir: Path,
) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Convergence comparison (multi-seed ribbon)
    convergence_data: dict[str, list[list[float]]] = {}
    for agent_name in agents:
        convergence_data[agent_name] = [
            train_results[agent_name][seed].episode_rewards for seed in seeds
        ]
    conv_path = plots_dir / "benchmark_convergence.png"
    plot_convergence_comparison(convergence_data, conv_path)
    print(f"Convergence plot saved to {conv_path}")

    # 2. Bar chart comparison (error bars = 95% CI across seeds)
    metrics_table: dict[str, dict[str, float]] = {}
    metrics_errors: dict[str, dict[str, float]] = {}
    for agent_name in agents:
        s = summary[agent_name]
        metrics_table[agent_name] = {k: v["mean"] for k, v in s.items()}
        metrics_errors[agent_name] = {k: v["ci95"] for k, v in s.items()}
    plot_benchmark_comparison(
        metrics_table,
        plots_dir / "benchmark_comparison.png",
        errors=metrics_errors,
    )
    print(f"Comparison plot saved to {plots_dir / 'benchmark_comparison.png'}")

    # 3. Epsilon overlay
    epsilon_data: dict[str, list[list[float]]] = {}
    for agent_name in agents:
        eps_lists = [
            train_results[agent_name][seed].episode_epsilons
            for seed in seeds
            if train_results[agent_name][seed].episode_epsilons
        ]
        if eps_lists:
            epsilon_data[agent_name] = eps_lists
    if epsilon_data:
        _plot_epsilon_comparison(epsilon_data, plots_dir / "benchmark_epsilon.png")
        print(f"Epsilon plot saved to {plots_dir / 'benchmark_epsilon.png'}")

    # 4. Individual training progress plots (all seeds overlaid)
    for agent_name in agents:
        plot_training_progress_multiseed(
            train_results[agent_name],
            agent_name,
            plots_dir / f"{agent_name}_training.png",
        )


def _plot_epsilon_comparison(
    epsilon_data: dict[str, list[list[float]]], output_path: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from taxi_driver.core.plotting import AGENT_COLORS as COLORS

    fig, ax = plt.subplots(figsize=(10, 5))
    for agent_name, runs in epsilon_data.items():
        color = COLORS.get(agent_name, None)
        min_len = min(len(r) for r in runs)
        arr = np.array([r[:min_len] for r in runs])
        mean = arr.mean(axis=0)
        ribbon = ci95_ribbon(arr)
        episodes = np.arange(1, min_len + 1)
        ax.plot(episodes, mean, label=agent_name, color=color, linewidth=2)
        ax.fill_between(episodes, mean - ribbon, mean + ribbon, alpha=0.15, color=color)

    ax.set_xlabel("Episode")
    ax.set_ylabel("Epsilon")
    ax.set_title("Epsilon Decay Comparison")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ── CLI ──────────────────────────────────────────────────────────────────────


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="taxi-driver benchmark",
        description="Run comparative benchmark of RL agents on Taxi-v3",
    )
    parser.add_argument(
        "--agents",
        nargs="+",
        default=DEFAULT_AGENTS,
        choices=DEFAULT_AGENTS,
        help=f"Agents to benchmark (default: {DEFAULT_AGENTS})",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
        help=f"Seeds to use (default: {DEFAULT_SEEDS})",
    )
    parser.add_argument(
        "--train-episodes",
        type=int,
        default=DEFAULT_TRAIN_EPISODES,
        help=f"Training episodes per run (default: {DEFAULT_TRAIN_EPISODES})",
    )
    parser.add_argument(
        "--test-episodes",
        type=int,
        default=DEFAULT_TEST_EPISODES,
        help=f"Test episodes per run (default: {DEFAULT_TEST_EPISODES})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmark_output"),
        help="Output directory (default: benchmark_output/)",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Override run id (default: {YYYY-MM-DD_HH-MM-SS}_{git_short_sha})",
    )
    parser.add_argument(
        "--eval-mode",
        choices=EVAL_MODES,
        default=DEFAULT_EVAL_MODE,
        help=(
            "'sampled' evaluates on --test-episodes random start states; "
            "'exhaustive' evaluates once from each of the 300 valid Taxi-v3 "
            "start states (ignores --test-episodes)"
        ),
    )
    parser.add_argument(
        "--hp-json",
        default=None,
        help=(
            'Per-agent hyperparam overrides as JSON, e.g. \'{"dqn":{"lr":0.001},'
            '"qlearning":{"alpha":0.2}}\''
        ),
    )
    return parser.parse_args(argv)


def _parse_hp_json(raw: str | None) -> dict | None:
    if raw is None:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid --hp-json: {exc}") from exc
    if not isinstance(data, dict):
        raise SystemExit("--hp-json must decode to an object of {agent: {hp: val}}")
    for agent, hps in data.items():
        if not isinstance(hps, dict):
            raise SystemExit(f"--hp-json[{agent!r}] must be an object")
    return data


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    print(
        f"Benchmark: {len(args.agents)} agents x {len(args.seeds)} seeds"
        f" x {args.train_episodes} episodes"
    )

    run_benchmark(
        agents=args.agents,
        seeds=args.seeds,
        train_episodes=args.train_episodes,
        test_episodes=args.test_episodes,
        output_dir=args.output_dir,
        run_name=args.run_name,
        hyperparam_overrides=_parse_hp_json(args.hp_json),
        eval_mode=args.eval_mode,
    )


if __name__ == "__main__":
    main()
