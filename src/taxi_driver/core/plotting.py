from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from taxi_driver.core.metrics import TrainResult

matplotlib.use("Agg")

AGENT_COLORS: dict[str, str] = {
    "random": "#999999",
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


def _plot_loss(ax: plt.Axes, losses: list[float]) -> None:
    episodes = range(1, len(losses) + 1)
    window = min(100, len(losses))
    rolling_avg = np.convolve(losses, np.ones(window) / window, mode="valid")

    ax.plot(episodes, losses, alpha=0.3, label="Episode loss", color="indianred")
    if len(rolling_avg) > 0:
        ax.plot(
            range(window, len(losses) + 1),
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


def plot_convergence_comparison(
    convergence_data: dict[str, list[list[float]]],
    output_path: Path,
    window: int = 100,
) -> None:
    """Plot rolling-average reward curves for multiple agents.

    *convergence_data* maps agent name → list of per-seed episode reward lists.
    When multiple seeds are provided, the mean is plotted with a ±1σ ribbon.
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
            std = arr.std(axis=0)
            ax.fill_between(episodes, mean - std, mean + std, alpha=0.15, color=color)

    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward (rolling avg)")
    ax.set_title("Convergence Comparison")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
