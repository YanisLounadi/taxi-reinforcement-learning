"""Hyperparameter sweep: benchmark a SINGLE agent across a parameter grid.

Complements the multi-agent benchmark: same protocol (N seeds per config,
decoupled eval seed, sampled or exhaustive evaluation), but the axis of
comparison is hyperparameter values instead of algorithms.

Usage:
    python -m taxi_driver.sweep --agent qlearning --param alpha=0.05,0.1,0.3,0.5
    python -m taxi_driver.sweep --agent dqn --param lr=0.0005,0.001,0.005 \
        --param target_update_freq=20,100,500 --seeds 42 123 456
"""

from __future__ import annotations

import argparse
import itertools
import json
import platform as _platform
import re
import sys
import time
from pathlib import Path

from tqdm import tqdm

from taxi_driver.benchmark import (
    _allocate_run_dir,
    _git_info,
    _make_run_id,
    _rebuild_index,
    _run_single_seed,
    _utc_now_iso,
)
from taxi_driver.core.defaults import (
    DEFAULT_AGENTS,
    DEFAULT_EVAL_MODE,
    DEFAULT_SEEDS,
    DEFAULT_TEST_EPISODES,
    DEFAULT_TRAIN_EPISODES,
    EVAL_MODES,
)
from taxi_driver.core.plotting import plot_convergence_comparison, plot_sweep_kpis
from taxi_driver.core.stats import stats as _stats

# Sweeps run several configs, so default to fewer seeds than the benchmark.
DEFAULT_SWEEP_SEEDS: list[int] = DEFAULT_SEEDS[:3]

# Hyperparameters that must be parsed as ints (mirrors the Launch page).
# double_dqn sweeps as 0,1 (parsed to int, read as bool by the agent).
_INT_KEYS = {
    "batch_size",
    "replay_buffer_size",
    "target_update_freq",
    "target_update_freq_steps",
    "double_dqn",
}
_UNSWEEPABLE = {"hidden_sizes"}  # list-valued: not expressible as a=v1,v2 grid


def _parse_param(raw: str) -> tuple[str, list]:
    """Parse 'alpha=0.05,0.1,0.5' into ('alpha', [0.05, 0.1, 0.5])."""
    if "=" not in raw:
        raise SystemExit(f"--param must look like name=v1,v2,... (got {raw!r})")
    key, _, values_raw = raw.partition("=")
    key = key.strip()
    if key in _UNSWEEPABLE:
        raise SystemExit(f"--param {key} is not sweepable (list-valued)")
    tokens = [t.strip() for t in values_raw.split(",") if t.strip()]
    if len(tokens) < 2:
        raise SystemExit(f"--param {key} needs at least 2 values to sweep")
    caster = int if key in _INT_KEYS else float
    try:
        values = [caster(t) for t in tokens]
    except ValueError as exc:
        raise SystemExit(f"Invalid value for --param {key}: {exc}") from exc
    if len(set(values)) != len(values):
        raise SystemExit(f"--param {key} has duplicate values")
    return key, values


def _config_label(config: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in config.items())


def _safe_dirname(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.=-]+", "_", label)


def run_sweep(
    agent: str,
    params: dict[str, list],
    seeds: list[int],
    train_episodes: int,
    test_episodes: int,
    output_dir: Path,
    run_name: str | None = None,
    eval_mode: str = DEFAULT_EVAL_MODE,
) -> dict:
    """Run the full sweep grid and return the sweep summary dict."""
    configs = [
        dict(zip(params.keys(), combo)) for combo in itertools.product(*params.values())
    ]
    total_runs = len(configs) * len(seeds)
    print(
        f"Sweep: {agent} x {len(configs)} configs x {len(seeds)} seeds"
        f" = {total_runs} runs of {train_episodes} episodes"
    )
    if total_runs > 50:
        print(f"⚠ Large grid: {total_runs} runs — consider fewer values or seeds.")

    output_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = output_dir / "runs"
    runs_dir.mkdir(exist_ok=True)

    git = _git_info()
    run_id = run_name or f"sweep_{agent}_{_make_run_id(git)}"
    run_dir = _allocate_run_dir(runs_dir, run_id, explicit=run_name is not None)
    run_id = run_dir.name

    plots_dir = run_dir / "plots"
    plots_dir.mkdir()
    models_dir = run_dir / "models"
    models_dir.mkdir()

    started_at = _utc_now_iso()
    start_mono = time.monotonic()
    print(f"Run ID: {run_id}  →  {run_dir}")

    config_entries: list[dict] = []
    convergence: dict[str, list[list[float]]] = {}
    timeseries: dict[str, dict[str, list]] = {}

    for config in configs:
        label = _config_label(config)
        print(f"\n▸ {label}")
        config_models_dir = models_dir / _safe_dirname(label)
        config_models_dir.mkdir()

        bar = tqdm(
            total=len(seeds) * train_episodes,
            desc=f"  {label}",
            unit="ep",
            dynamic_ncols=True,
        )
        per_seed: dict[str, dict] = {}
        train_rewards: list[list[float]] = []
        hyperparams_used: dict = {}
        for idx, seed in enumerate(seeds):
            seed_val, result_dict, train_result, agent_hp = _run_single_seed(
                agent,
                seed,
                train_episodes,
                test_episodes,
                config_models_dir,
                bar,
                hyperparam_overrides=config,
                eval_mode=eval_mode,
            )
            per_seed[str(seed_val)] = {
                "test": {
                    k: v
                    for k, v in result_dict["test"].items()
                    if not isinstance(v, list)
                },
                "train": {"training_time": result_dict["train"]["training_time"]},
            }
            train_rewards.append(train_result.episode_rewards)
            if idx == 0:
                hyperparams_used = agent_hp
        bar.close()

        summary = {
            metric: _stats([d["test"][metric] for d in per_seed.values()])
            for metric in ("mean_reward", "mean_steps", "success_rate")
        }
        summary["training_time"] = _stats(
            [d["train"]["training_time"] for d in per_seed.values()]
        )
        print(
            f"  reward={summary['mean_reward']['mean']:.2f}"
            f" ± {summary['mean_reward']['ci95']:.1f} (CI95)"
            f" | success={summary['success_rate']['mean'] * 100:.1f}%"
        )

        config_entries.append(
            {
                "label": label,
                "hyperparams": config,
                "hyperparams_used": hyperparams_used,
                "summary": summary,
                "per_seed": per_seed,
            }
        )
        convergence[label] = train_rewards
        timeseries[label] = {
            str(seed): rewards for seed, rewards in zip(seeds, train_rewards)
        }

    # ── artifacts ────────────────────────────────────────────────────────
    duration = time.monotonic() - start_mono
    sweep_doc = {
        "run_id": run_id,
        "type": "sweep",
        "agent": agent,
        "params": params,
        "seeds": seeds,
        "train_episodes": train_episodes,
        "test_episodes": test_episodes,
        "eval_mode": eval_mode,
        "configs": config_entries,
    }
    (run_dir / "sweep.json").write_text(json.dumps(sweep_doc, indent=2) + "\n")
    (run_dir / "timeseries.json").write_text(json.dumps(timeseries))

    best = max(config_entries, key=lambda c: c["summary"]["mean_reward"]["mean"])
    manifest = {
        "run_id": run_id,
        "type": "sweep",
        "started_at": started_at,
        "ended_at": _utc_now_iso(),
        "duration_s": round(duration, 3),
        "cli_argv": sys.argv[1:],
        "git": git,
        "python": _platform.python_version(),
        "platform": _platform.platform(),
        "agents": [agent],
        "seeds": seeds,
        "train_episodes": train_episodes,
        "test_episodes": test_episodes,
        "eval_mode": eval_mode,
        "sweep_params": params,
        "headline": {
            agent: {
                "best_config": best["label"],
                "mean_reward": best["summary"]["mean_reward"]["mean"],
                "mean_reward_ci95": best["summary"]["mean_reward"]["ci95"],
                "success_rate": best["summary"]["success_rate"]["mean"],
            }
        },
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # ── plots ────────────────────────────────────────────────────────────
    conv_path = plots_dir / "sweep_convergence.png"
    plot_convergence_comparison(convergence, conv_path)
    print(f"\nConvergence plot saved to {conv_path}")

    if len(params) == 1:
        param_name = next(iter(params))
        values = params[param_name]
        stats_per_kpi = {
            kpi: [
                (c["summary"][kpi]["mean"], c["summary"][kpi]["ci95"])
                for c in config_entries
            ]
            for kpi in ("mean_reward", "success_rate", "mean_steps")
        }
        kpi_path = plots_dir / f"sweep_{param_name}_kpis.png"
        plot_sweep_kpis(agent, param_name, values, stats_per_kpi, kpi_path)
        print(f"KPI-vs-{param_name} plot saved to {kpi_path}")

    _rebuild_index(output_dir)

    print(f"\nBest config: {best['label']}")
    print(f"Run artifacts → {run_dir}")
    return sweep_doc


# ── CLI ──────────────────────────────────────────────────────────────────────


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="taxi-driver sweep",
        description="Benchmark ONE agent while varying hyperparameter values",
    )
    parser.add_argument(
        "--agent",
        required=True,
        choices=DEFAULT_AGENTS,
        help="Agent to sweep",
    )
    parser.add_argument(
        "--param",
        action="append",
        required=True,
        metavar="NAME=V1,V2,...",
        help=(
            "Hyperparameter and comma-separated values, e.g. alpha=0.05,0.1,0.5. "
            "Repeat for a multi-parameter grid (cartesian product)"
        ),
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SWEEP_SEEDS,
        help=f"Seeds per config (default: {DEFAULT_SWEEP_SEEDS})",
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
        "--eval-mode",
        choices=EVAL_MODES,
        default=DEFAULT_EVAL_MODE,
        help="Evaluation mode: sampled episodes or all 300 initial states",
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
        help="Override run id (default: sweep_{agent}_{timestamp}_{git_short_sha})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    params: dict[str, list] = {}
    for raw in args.param:
        key, values = _parse_param(raw)
        if key in params:
            raise SystemExit(f"--param {key} given twice")
        params[key] = values

    run_sweep(
        agent=args.agent,
        params=params,
        seeds=args.seeds,
        train_episodes=args.train_episodes,
        test_episodes=args.test_episodes,
        output_dir=args.output_dir,
        run_name=args.run_name,
        eval_mode=args.eval_mode,
    )


if __name__ == "__main__":
    main()
