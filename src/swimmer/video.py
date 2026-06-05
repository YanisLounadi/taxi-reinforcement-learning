"""Video capture of an agent's policy — the visual payoff of this bonus.

Rolls out a greedy episode in an ``rgb_array`` env, captures frames, optionally
burns a caption onto them, and writes an MP4. Used to snapshot the policy at
training checkpoints so you can watch the swimmer go from random flailing to a
coordinated stroke.
"""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np

try:
    from PIL import Image, ImageDraw

    _PIL_OK = True
except ImportError:  # pragma: no cover - imageio pulls Pillow in practice
    _PIL_OK = False


def annotate_frame(frame: np.ndarray, text: str) -> np.ndarray:
    """Burn a caption onto the top-left of a frame (no-op if Pillow missing)."""
    if not _PIL_OK or not text:
        return frame
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    # Simple shadowed text using the default bitmap font (no font file needed).
    draw.text((7, 7), text, fill=(0, 0, 0))
    draw.text((6, 6), text, fill=(255, 255, 255))
    return np.asarray(img)


def rollout_frames(
    agent,
    env,
    *,
    max_steps: int = 1000,
    seed: int | None = None,
    caption: str | None = None,
) -> tuple[list[np.ndarray], float]:
    """Play one greedy episode, returning (frames, episode_return).

    ``env`` must use ``render_mode="rgb_array"`` and match the agent's action
    space (discretised for DQN, continuous for TD3).
    """
    frames: list[np.ndarray] = []
    state, _ = env.reset(seed=seed)
    total_reward = 0.0
    terminated = truncated = False
    steps = 0
    while not (terminated or truncated) and steps < max_steps:
        action = agent.get_action(state)
        state, reward, terminated, truncated, _ = env.step(action)
        total_reward += float(reward)
        steps += 1
        frame = np.asarray(env.render())
        if caption is not None:
            frame = annotate_frame(frame, f"{caption}  return={total_reward:6.1f}")
        frames.append(frame)
    return frames, total_reward


def write_mp4(path: Path, frames: list[np.ndarray], fps: int = 30) -> None:
    """Write a list of RGB frames to an MP4 file (creates parent dirs)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, frames, fps=fps, macro_block_size=None)


def title_card(
    shape: tuple[int, int, int], text: str, n_frames: int
) -> list[np.ndarray]:
    """Build ``n_frames`` identical black title-card frames with centered text."""
    h, w, _ = shape
    base = np.zeros((h, w, 3), dtype=np.uint8)
    if _PIL_OK and text:
        img = Image.fromarray(base)
        draw = ImageDraw.Draw(img)
        draw.text((w // 2 - 4 * len(text), h // 2), text, fill=(255, 255, 255))
        base = np.asarray(img)
    return [base] * n_frames
