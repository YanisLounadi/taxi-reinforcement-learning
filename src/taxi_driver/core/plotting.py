from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from taxi_driver.core.metrics import TrainResult
from taxi_driver.core.stats import ci95_ribbon

matplotlib.use("Agg")

AGENT_COLORS: dict[str, str] = {
    "random": "#999999",
    "montecarlo": "#27ae60",
    "sarsa": "#e67e22",
    "qlearning": "#2980b9",
    "dqn": "#8e44ad",
}


def _plot_reward(ax: plt.Axes, rewards: list[float]) -> None:
    episodes = range(1, len(rewards) + 1)
    window = min(100, len(rewards))
    rolling_avg = np.convolve(rewards, np.ones(window) / window, mode="valid")

    ax.plot(episodes, rewards, alpha=0.3, label="Episode reward", color="steelblue")
    if len(rolling_avg) > 0:
        ax.plot(
            range(window, len(rewards) + 1),
            rolling_avg,
            label=f"Rolling avg ({window} ep)",
            color="darkblue",
            linewidth=2,
        )
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.set_title("Reward")
    ax.legend()
    ax.grid(True, alpha=0.3)


def _nan_rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Rolling mean that ignores NaN entries (mode='valid' alignment)."""
    kernel = np.ones(window)
    finite = np.isfinite(values).astype(float)
    total = np.convolve(np.nan_to_num(values), kernel, mode="valid")
    count = np.convolve(finite, kernel, mode="valid")
    with np.errstate(invalid="ignore"):
        return np.where(count > 0, total / count, np.nan)


def _plot_loss(ax: plt.Axes, losses: list[float | None]) -> None:
    # None entries mark episodes with no optimizer step (e.g. before the DQN
    # replay buffer fills); they become NaN and are excluded from the average.
    arr = np.array([np.nan if v is None else v for v in losses], dtype=float)
    episodes = range(1, len(arr) + 1)
    window = min(100, len(arr))
    rolling_avg = _nan_rolling_mean(arr, window)

    ax.plot(episodes, arr, alpha=0.3, label="Episode loss", color="indianred")
    if len(rolling_avg) > 0:
        ax.plot(
            range(window, len(arr) + 1),
            rolling_avg,
            label=f"Rolling avg ({window} ep)",
            color="darkred",
            linewidth=2,
        )
    ax.set_xlabel("Episode")
    ax.set_ylabel("Loss")
    ax.set_title("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)


def _plot_epsilon(ax: plt.Axes, epsilons: list[float]) -> None:
    episodes = range(1, len(epsilons) + 1)
    ax.plot(episodes, epsilons, color="green", linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Epsilon")
    ax.set_title("Epsilon Decay")
    ax.grid(True, alpha=0.3)


def plot_training_progress(
    train_result: TrainResult, agent_name: str, output_path: Path
) -> None:
    """Plot reward (+ loss + epsilon when available) and save to file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    has_losses = len(train_result.episode_losses) > 0
    has_epsilons = len(train_result.episode_epsilons) > 0

    if has_losses and has_epsilons:
        n_panels = 3
    elif has_epsilons:
        n_panels = 2
    else:
        n_panels = 1

    fig, axes = plt.subplots(n_panels, 1, figsize=(10, 5 * n_panels))
    if n_panels == 1:
        axes = [axes]

    _plot_reward(axes[0], train_result.episode_rewards)

    if n_panels == 3:
        _plot_loss(axes[1], train_result.episode_losses)
        _plot_epsilon(axes[2], train_result.episode_epsilons)
    elif n_panels == 2:
        _plot_epsilon(axes[1], train_result.episode_epsilons)

    fig.suptitle(f"Training Progress: {agent_name}", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_training_progress_multiseed(
    train_results: dict[int, TrainResult],
    agent_name: str,
    output_path: Path,
    window: int = 100,
) -> None:
    """Training progress with ALL seeds overlaid, not just the first one.

    Rewards: one thin rolling-average curve per seed plus the bold mean with a
    CI95 ribbon. Loss (when present, NaN-aware) and epsilon show the mean.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = list(train_results.values())
    seeds = list(train_results.keys())
    color = AGENT_COLORS.get(agent_name, "steelblue")

    has_losses = any(v is not None for r in results for v in r.episode_losses)
    has_epsilons = any(len(r.episode_epsilons) > 0 for r in results)
    n_panels = 1 + int(has_losses) + int(has_epsilons)

    fig, axes = plt.subplots(n_panels, 1, figsize=(10, 5 * n_panels))
    if n_panels == 1:
        axes = [axes]

    # ── rewards: per-seed rolling curves + mean ± CI95 ──────────────────
    ax = axes[0]
    rolling_runs = []
    for seed, r in zip(seeds, results):
        w = min(window, len(r.episode_rewards))
        ravg = np.convolve(r.episode_rewards, np.ones(w) / w, mode="valid")
        rolling_runs.append(ravg)
        ax.plot(
            range(w, len(r.episode_rewards) + 1),
            ravg,
            alpha=0.35,
            linewidth=1,
            color=color,
            label=f"seed {seed}" if len(seeds) <= 6 else None,
        )
    min_len = min(len(r) for r in rolling_runs)
    arr = np.array([r[:min_len] for r in rolling_runs])
    mean = arr.mean(axis=0)
    episodes = np.arange(window, window + min_len)
    ax.plot(episodes, mean, color=color, linewidth=2.5, label="mean")
    if arr.shape[0] > 1:
        ribbon = ci95_ribbon(arr)
        ax.fill_between(
            episodes,
            mean - ribbon,
            mean + ribbon,
            alpha=0.2,
            color=color,
            label="CI95",
        )
    ax.set_xlabel("Episode")
    ax.set_ylabel(f"Reward (rolling avg {window} ep)")
    ax.set_title(f"Reward — {len(seeds)} seeds")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    panel = 1
    if has_losses:
        ax = axes[panel]
        panel += 1
        loss_runs = [
            np.array(
                [np.nan if v is None else v for v in r.episode_losses], dtype=float
            )
            for r in results
        ]
        min_len = min(len(losses) for losses in loss_runs)
        arr = np.array([losses[:min_len] for losses in loss_runs])
        with np.errstate(invalid="ignore"):
            mean_loss = np.nanmean(arr, axis=0)
        w = min(window, min_len)
        smoothed = _nan_rolling_mean(mean_loss, w)
        ax.plot(range(w, min_len + 1), smoothed, color="darkred", linewidth=2)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Loss (mean over seeds)")
        ax.set_title("Loss")
        ax.grid(True, alpha=0.3)

    if has_epsilons:
        ax = axes[panel]
        eps_runs = [r.episode_epsilons for r in results if r.episode_epsilons]
        min_len = min(len(e) for e in eps_runs)
        mean_eps = np.array([e[:min_len] for e in eps_runs]).mean(axis=0)
        ax.plot(range(1, min_len + 1), mean_eps, color="green", linewidth=2)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Epsilon")
        ax.set_title("Epsilon Decay")
        ax.grid(True, alpha=0.3)

    fig.suptitle(f"Training Progress: {agent_name}", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_benchmark_comparison(
    metrics_table: dict[str, dict[str, float]],
    output_path: Path,
    *,
    errors: dict[str, dict[str, float]] | None = None,
) -> None:
    """Plot grouped bar chart comparing agents on standard metrics.

    If *errors* is provided, error bars (±1σ) are drawn on each bar.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not metrics_table:
        return

    agents = list(metrics_table.keys())
    metric_names = ["mean_reward", "mean_steps", "success_rate", "training_time"]
    metric_labels = [
        "Mean Reward",
        "Mean Steps",
        "Success Rate (%)",
        "Training Time (s)",
    ]

    fig, axes = plt.subplots(1, len(metric_names), figsize=(16, 5))

    for ax, metric, label in zip(axes, metric_names, metric_labels):
        values = [metrics_table[a].get(metric, 0) for a in agents]
        errs = None
        if errors is not None:
            errs = [errors[a].get(metric, 0) for a in agents]
        # Convert success_rate to percentage for display
        if metric == "success_rate":
            values = [v * 100 for v in values]
            if errs is not None:
                errs = [e * 100 for e in errs]
        colors = [AGENT_COLORS.get(a, "steelblue") for a in agents]
        bars = ax.bar(agents, values, color=colors, yerr=errs, capsize=5)
        ax.set_title(label)
        ax.set_ylabel(label)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.suptitle("Benchmark Comparison", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_sweep_kpis(
    agent_name: str,
    param_name: str,
    values: list,
    stats_per_kpi: dict[str, list[tuple[float, float]]],
    output_path: Path,
) -> None:
    """Plot test KPIs against the swept hyperparameter values.

    *stats_per_kpi* maps KPI name → [(mean, ci95_half_width), ...] aligned
    with *values*. Error bars show the 95% CI across seeds.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    kpi_labels = {
        "mean_reward": "Mean Reward",
        "success_rate": "Success Rate (%)",
        "mean_steps": "Mean Steps",
    }
    kpis = [k for k in kpi_labels if k in stats_per_kpi]

    fig, axes = plt.subplots(1, len(kpis), figsize=(5.5 * len(kpis), 4.5))
    if len(kpis) == 1:
        axes = [axes]

    for ax, kpi in zip(axes, kpis):
        means = [m for m, _ in stats_per_kpi[kpi]]
        errs = [e for _, e in stats_per_kpi[kpi]]
        if kpi == "success_rate":
            means = [m * 100 for m in means]
            errs = [e * 100 for e in errs]
        ax.errorbar(
            values,
            means,
            yerr=errs,
            marker="o",
            capsize=4,
            linewidth=2,
            color=AGENT_COLORS.get(agent_name, "steelblue"),
        )
        ax.set_xlabel(param_name)
        ax.set_ylabel(kpi_labels[kpi])
        ax.set_title(kpi_labels[kpi])
        span = max(values) / min(values) if min(values) > 0 else 1
        if span >= 20:  # log-ish grids (e.g. lr=1e-4..1e-1) read better in log
            ax.set_xscale("log")
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        f"{agent_name}: test KPIs vs {param_name} (error bars = 95% CI)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_convergence_comparison(
    convergence_data: dict[str, list[list[float]]],
    output_path: Path,
    window: int = 100,
) -> None:
    """Plot rolling-average reward curves for multiple agents.

    *convergence_data* maps agent name → list of per-seed episode reward lists.
    When multiple seeds are provided, the mean is plotted with a CI95 ribbon.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6))

    for agent_name, runs in convergence_data.items():
        color = AGENT_COLORS.get(agent_name, None)

        # Compute rolling averages for each seed run
        rolling_runs = []
        for rewards in runs:
            w = min(window, len(rewards))
            ravg = np.convolve(rewards, np.ones(w) / w, mode="valid")
            rolling_runs.append(ravg)

        # Align to shortest run
        min_len = min(len(r) for r in rolling_runs)
        arr = np.array([r[:min_len] for r in rolling_runs])
        mean = arr.mean(axis=0)
        episodes = np.arange(window, window + min_len)

        ax.plot(episodes, mean, label=agent_name, color=color, linewidth=2)
        if arr.shape[0] > 1:
            ribbon = ci95_ribbon(arr)
            ax.fill_between(
                episodes, mean - ribbon, mean + ribbon, alpha=0.15, color=color
            )

    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward (rolling avg)")
    ax.set_title("Convergence Comparison (ribbon = CI95 across seeds)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
