from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from taxi_driver.core.metrics import TrainResult

matplotlib.use("Agg")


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
    metrics_table: dict[str, dict[str, float]], output_path: Path
) -> None:
    """Plot grouped bar chart comparing agents on standard metrics."""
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
        # Convert success_rate to percentage for display
        if metric == "success_rate":
            values = [v * 100 for v in values]
        bars = ax.bar(agents, values, color="steelblue")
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
