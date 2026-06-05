"""Training pipeline for the Swimmer agents with video checkpoints.

Trains an agent in segments so the policy can be snapshotted (video + weights)
at fractional milestones of training. Writes JSON artifacts and plots under
``swimmer_output/runs/<run_id>/`` so the learning curve and the agent's visible
progress can be inspected side by side.
"""

from __future__ import annotations

import json
import platform as _platform
import shutil
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from tqdm import tqdm

import swimmer.agents  # noqa: F401 - registers swimmer-dqn / swimmer-td3
from swimmer.env import make_swimmer_env
from swimmer.video import rollout_frames, title_card, write_mp4
from taxi_driver.agents.base import BaseAgent
from taxi_driver.benchmark import _git_info, _make_run_id
from taxi_driver.core.callbacks import EpisodeMetrics
from taxi_driver.core.config import AgentConfig
from taxi_driver.core.metrics import TrainResult
from taxi_driver.core.plotting import plot_training_progress

DEFAULT_CHECKPOINT_FRACTIONS: list[float] = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
DEFAULT_N_BINS = 5
MONTAGE_CLIP_STEPS = 150  # frames per checkpoint in the progression montage


def _episode_marks(n_episodes: int, fractions: list[float]) -> list[int]:
    """Episode indices at which to snapshot the policy (always includes 0 & N)."""
    marks = {0, n_episodes}
    marks |= {int(round(f * n_episodes)) for f in fractions}
    return sorted(m for m in marks if 0 <= m <= n_episodes)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def train_swimmer(
    agent_name: str,
    *,
    episodes: int,
    seed: int = 42,
    n_bins: int | None = None,
    hyperparams: dict | None = None,
    output_dir: Path = Path("swimmer_output"),
    run_name: str | None = None,
    record_video: bool = True,
    checkpoint_fractions: list[float] | None = None,
    eval_seed: int | None = None,
    video_fps: int = 30,
    max_episode_steps: int | None = None,
) -> dict:
    """Train one Swimmer agent end to end and write its run artifacts.

    Returns the manifest dict.
    """
    if agent_name not in ("swimmer-dqn", "swimmer-td3"):
        raise ValueError(f"Unknown swimmer agent: {agent_name}")

    is_dqn = agent_name == "swimmer-dqn"
    if is_dqn and n_bins is None:
        n_bins = DEFAULT_N_BINS
    if not is_dqn:
        n_bins = None  # TD3 uses the native continuous action space
    fractions = checkpoint_fractions or DEFAULT_CHECKPOINT_FRACTIONS
    hyperparams = hyperparams or {}
    eval_seed = eval_seed if eval_seed is not None else seed + 10_000

    # Run directory.
    git = _git_info()
    run_id = run_name or _make_run_id(git)
    run_dir = output_dir / "runs" / run_id
    (run_dir / "videos").mkdir(parents=True, exist_ok=True)
    (run_dir / "models").mkdir(parents=True, exist_ok=True)
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)
    print(f"Run ID: {run_id}  ->  {run_dir}")

    # Envs: training has no rendering (speed); eval renders for video.
    train_env = make_swimmer_env(
        seed=seed, n_bins=n_bins, max_episode_steps=max_episode_steps
    )
    eval_env = (
        make_swimmer_env(
            render_mode="rgb_array",
            seed=eval_seed,
            n_bins=n_bins,
            max_episode_steps=max_episode_steps,
        )
        if record_video
        else None
    )
    agent = BaseAgent.get_agent_class(agent_name)(
        train_env, AgentConfig(seed=seed, hyperparams=hyperparams)
    )

    started_at = _utc_now_iso()

    # Accumulators across training segments.
    rewards: list[float] = []
    steps: list[int] = []
    losses: list[float] = []
    epsilons: list[float] = []
    training_time = 0.0
    checkpoints: list[dict] = []
    montage: list[np.ndarray] = []

    marks = _episode_marks(episodes, fractions)

    def _capture(ep_done: int) -> None:
        if eval_env is None:
            return
        caption = f"{agent_name}  ep {ep_done}"
        frames, ret = rollout_frames(agent, eval_env, seed=eval_seed, caption=caption)
        video_rel = f"videos/checkpoint_ep{ep_done:06d}.mp4"
        model_rel = f"models/{agent_name}_ep{ep_done:06d}.npz"
        write_mp4(run_dir / video_rel, frames, fps=video_fps)
        agent.save(run_dir / model_rel)
        checkpoints.append(
            {
                "episode": ep_done,
                "fraction": round(ep_done / episodes, 4) if episodes else 0.0,
                "return": round(float(ret), 3),
                "video": video_rel,
                "model": model_rel,
            }
        )
        # Build progression montage: a short title card + a capped clip.
        montage.extend(title_card(frames[0].shape, f"ep {ep_done}", video_fps // 2))
        montage.extend(frames[:MONTAGE_CLIP_STEPS])
        print(f"  checkpoint ep {ep_done}: greedy return = {ret:.1f}")

    # Progress bar across the whole training, fed by the agent callback.
    recent: deque[float] = deque(maxlen=100)
    bar = tqdm(total=episodes, desc=f"Training {agent_name}", unit="ep")

    def on_episode(m: EpisodeMetrics) -> None:
        recent.append(m.reward)
        postfix = {"reward": f"{sum(recent) / len(recent):.1f}"}
        if is_dqn:
            postfix["eps"] = f"{m.epsilon:.3f}"
        bar.set_postfix(postfix, refresh=False)
        bar.update(1)

    # Snapshot the untrained (random) policy, then train segment by segment.
    _capture(marks[0])
    for prev, mark in zip(marks, marks[1:], strict=False):
        segment = mark - prev
        if segment <= 0:
            continue
        result = agent.train(episodes=segment, on_episode=on_episode)
        rewards.extend(result.episode_rewards)
        steps.extend(result.episode_steps)
        losses.extend(result.episode_losses)
        epsilons.extend(result.episode_epsilons)
        training_time += result.training_time
        _capture(mark)
    bar.close()

    # Final evaluation (greedy) for the headline number.
    test_result = agent.test(episodes=5)

    # Persist artifacts.
    full_train = TrainResult(
        episode_rewards=rewards,
        episode_steps=steps,
        training_time=training_time,
        episode_losses=losses,
        episode_epsilons=epsilons,
    )
    (run_dir / "timeseries.json").write_text(
        json.dumps(
            {
                "episode_rewards": rewards,
                "episode_steps": steps,
                "episode_losses": losses,
                "episode_epsilons": epsilons,
            }
        )
    )
    (run_dir / "checkpoints.json").write_text(json.dumps(checkpoints, indent=2))

    # Best checkpoint: training can be unstable (DQN especially), so keep the
    # highest-return snapshot as best.npz alongside the final model.
    best = max(checkpoints, key=lambda c: c["return"]) if checkpoints else None
    if best is not None:
        shutil.copyfile(
            run_dir / best["model"], run_dir / "models" / f"{agent_name}_best.npz"
        )

    manifest = {
        "run_id": run_id,
        "agent": agent_name,
        "env_id": "Swimmer-v5",
        "n_bins": n_bins,
        "seed": seed,
        "episodes": episodes,
        "started_at": started_at,
        "ended_at": _utc_now_iso(),
        "duration_s": round(training_time, 3),
        "git": git,
        "python": _platform.python_version(),
        "platform": _platform.platform(),
        "hyperparams_used": {
            k: getattr(agent, k)
            for k in ("lr", "gamma", "batch_size", "hidden_sizes")
            if hasattr(agent, k)
        },
        "headline": {
            "test_mean_reward": round(test_result.mean_reward, 3),
            "test_mean_steps": round(test_result.mean_steps, 2),
            "train_mean_reward_last100": round(
                sum(rewards[-100:]) / len(rewards[-100:]), 3
            )
            if rewards
            else None,
            "final_checkpoint_return": checkpoints[-1]["return"]
            if checkpoints
            else None,
            "best_checkpoint_episode": best["episode"] if best else None,
            "best_checkpoint_return": best["return"] if best else None,
        },
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # Save final model + plots.
    agent.save(run_dir / "models" / f"{agent_name}_final.npz")
    if rewards:
        plot_training_progress(
            full_train, agent_name, run_dir / "plots" / "training.png"
        )
    _plot_checkpoint_returns(checkpoints, run_dir / "plots" / "checkpoint_returns.png")
    if record_video and montage:
        write_mp4(run_dir / "videos" / "progression.mp4", montage, fps=video_fps)

    train_env.close()
    if eval_env is not None:
        eval_env.close()

    print(f"\nDone. Artifacts in {run_dir}")
    print(f"  test mean reward: {test_result.mean_reward:.2f}")
    return manifest


def _plot_checkpoint_returns(checkpoints: list[dict], out_path: Path) -> None:
    """Plot greedy return at each video checkpoint vs training episode."""
    if not checkpoints:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = [c["episode"] for c in checkpoints]
    ys = [c["return"] for c in checkpoints]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, ys, marker="o")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Greedy episode return")
    ax.set_title("Policy return at video checkpoints")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
