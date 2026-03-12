from __future__ import annotations

import sys
import time

import gymnasium as gym

from taxi_driver.core.metrics import EpisodeRecord

ACTION_NAMES = ["south", "north", "east", "west", "pickup", "dropoff"]


def replay_episode(record: EpisodeRecord, env: gym.Env) -> None:
    """Replay an episode step-by-step using ANSI rendering."""
    env.reset()
    total = 0.0

    for i, (state, action, reward, next_state) in enumerate(record.steps):
        # Set the environment to the current state for rendering
        env.unwrapped.s = state
        frame = env.render()
        # Clear terminal
        sys.stdout.write("\033[2J\033[H")
        if frame:
            sys.stdout.write(frame)
        total += reward
        if action < len(ACTION_NAMES):
            action_name = ACTION_NAMES[action]
        else:
            action_name = str(action)
        print(
            f"Step: {i + 1} | Action: {action_name} "
            f"| Reward: {reward:.0f} | Total: {total:.0f}"
        )
        sys.stdout.flush()
        time.sleep(0.3)

    print(
        f"\nEpisode finished: reward={record.total_reward:.0f}, "
        f"steps={record.step_count}"
    )
