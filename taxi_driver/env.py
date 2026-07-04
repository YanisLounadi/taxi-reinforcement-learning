"""Taxi-v3 environment helpers.

The project targets Gym/Gymnasium Taxi-v3.  Gymnasium is used when it is
installed; a compact local implementation keeps the app and tests runnable in
minimal environments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np


ACTION_NAMES = ["south", "north", "east", "west", "pickup", "dropoff"]
LOCATION_NAMES = ["R", "G", "Y", "B"]
LOCATIONS: Sequence[Tuple[int, int]] = ((0, 0), (0, 4), (4, 0), (4, 3))
GRID_SIZE = 5
STATE_COUNT = 500
ACTION_COUNT = 6
DEFAULT_MAX_STEPS = 200
TAXI_DESC = [
    "+---------+",
    "|R: | : :G|",
    "| : | : : |",
    "| : : : : |",
    "| | : | : |",
    "|Y| : |B: |",
    "+---------+",
]


@dataclass
class DiscreteSpace:
    n: int
    rng: np.random.Generator

    def sample(self) -> int:
        return int(self.rng.integers(self.n))


def encode_state(taxi_row: int, taxi_col: int, passenger: int, destination: int) -> int:
    value = taxi_row
    value *= 5
    value += taxi_col
    value *= 5
    value += passenger
    value *= 4
    value += destination
    return int(value)


def decode_state(state: int) -> Tuple[int, int, int, int]:
    destination = state % 4
    state //= 4
    passenger = state % 5
    state //= 5
    taxi_col = state % 5
    state //= 5
    taxi_row = state
    return int(taxi_row), int(taxi_col), int(passenger), int(destination)


def target_distance(state: int) -> int:
    taxi_row, taxi_col, passenger, destination = decode_state(state)
    target_row, target_col = LOCATIONS[passenger] if passenger < 4 else LOCATIONS[destination]
    return abs(taxi_row - target_row) + abs(taxi_col - target_col)


def render_state_grid(state: int) -> List[List[str]]:
    taxi_row, taxi_col, passenger, destination = decode_state(state)
    grid = [["." for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]

    for location_index, (row, col) in enumerate(LOCATIONS):
        label = LOCATION_NAMES[location_index]
        if location_index == destination:
            label = label.lower()
        if passenger == location_index:
            label = f"P{label.upper()}"
        grid[row][col] = label

    taxi_label = "T" if passenger != 4 else "TP"
    grid[taxi_row][taxi_col] = taxi_label
    return grid


def render_state_ascii(state: int) -> str:
    grid = render_state_grid(state)
    return "\n".join(" ".join(f"{cell:>2}" for cell in row) for row in grid)


class LocalTaxiEnv:
    """Small Taxi-v3 clone following Gym's transition semantics."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, max_steps: int = DEFAULT_MAX_STEPS, seed: Optional[int] = None):
        self.max_steps = int(max_steps)
        self.rng = np.random.default_rng(seed)
        self.observation_space = DiscreteSpace(STATE_COUNT, self.rng)
        self.action_space = DiscreteSpace(ACTION_COUNT, self.rng)
        self.s = 0
        self.steps = 0

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.observation_space.rng = self.rng
            self.action_space.rng = self.rng

        taxi_row = int(self.rng.integers(GRID_SIZE))
        taxi_col = int(self.rng.integers(GRID_SIZE))
        passenger = int(self.rng.integers(4))
        destination_choices = [idx for idx in range(4) if idx != passenger]
        destination = int(self.rng.choice(destination_choices))
        self.s = encode_state(taxi_row, taxi_col, passenger, destination)
        self.steps = 0
        return self.s, {}

    def step(self, action: int):
        taxi_row, taxi_col, passenger, destination = decode_state(self.s)
        reward = -1
        terminated = False
        illegal_action = False

        if action == 0 and taxi_row < GRID_SIZE - 1:
            taxi_row += 1
        elif action == 1 and taxi_row > 0:
            taxi_row -= 1
        elif action == 2 and taxi_col < GRID_SIZE - 1 and TAXI_DESC[1 + taxi_row][2 * taxi_col + 2] == ":":
            taxi_col += 1
        elif action == 3 and taxi_col > 0 and TAXI_DESC[1 + taxi_row][2 * taxi_col] == ":":
            taxi_col -= 1
        elif action == 4:
            if passenger < 4 and (taxi_row, taxi_col) == LOCATIONS[passenger]:
                passenger = 4
            else:
                reward = -10
                illegal_action = True
        elif action == 5:
            taxi_location = (taxi_row, taxi_col)
            if passenger == 4 and taxi_location == LOCATIONS[destination]:
                passenger = destination
                terminated = True
                reward = 20
            elif passenger == 4 and taxi_location in LOCATIONS:
                passenger = LOCATIONS.index(taxi_location)
                reward = -10
                illegal_action = True
            else:
                reward = -10
                illegal_action = True

        self.s = encode_state(taxi_row, taxi_col, passenger, destination)
        self.steps += 1
        truncated = self.steps >= self.max_steps and not terminated
        info = {
            "illegal_action": illegal_action,
            "success": terminated,
            "base_reward": reward,
        }
        return self.s, reward, terminated, truncated, info

    @staticmethod
    def encode(taxi_row: int, taxi_col: int, passenger: int, destination: int) -> int:
        return encode_state(taxi_row, taxi_col, passenger, destination)

    @staticmethod
    def decode(state: int) -> Tuple[int, int, int, int]:
        return decode_state(state)

    def render(self) -> str:
        return render_state_ascii(self.s)


class GymTaxiEnvAdapter:
    """Normalize Gymnasium's API and helper methods to the local interface."""

    def __init__(self, env):
        self.env = env
        self.observation_space = env.observation_space
        self.action_space = env.action_space

    @property
    def s(self) -> int:
        return int(self.env.unwrapped.s)

    def reset(self, seed: Optional[int] = None):
        return self.env.reset(seed=seed)

    def step(self, action: int):
        state, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info or {})
        info["illegal_action"] = reward == -10
        info["success"] = bool(terminated)
        info["base_reward"] = reward
        return int(state), float(reward), bool(terminated), bool(truncated), info

    @staticmethod
    def encode(taxi_row: int, taxi_col: int, passenger: int, destination: int) -> int:
        return encode_state(taxi_row, taxi_col, passenger, destination)

    @staticmethod
    def decode(state: int) -> Tuple[int, int, int, int]:
        return decode_state(state)

    def render(self) -> str:
        return render_state_ascii(self.s)


class RewardShapingWrapper:
    """Add distance-based shaping during training while preserving state dynamics."""

    def __init__(self, env, distance_weight: float = 0.0):
        self.env = env
        self.distance_weight = float(distance_weight)
        self.observation_space = env.observation_space
        self.action_space = env.action_space

    @property
    def s(self) -> int:
        return int(self.env.s)

    def reset(self, seed: Optional[int] = None):
        return self.env.reset(seed=seed)

    def step(self, action: int):
        previous_state = self.s
        next_state, reward, terminated, truncated, info = self.env.step(action)
        shaped_reward = float(reward)
        if self.distance_weight and not terminated:
            progress = target_distance(previous_state) - target_distance(next_state)
            shaped_reward += self.distance_weight * progress
        info = dict(info or {})
        info["base_reward"] = reward
        info["shaped_reward"] = shaped_reward
        return next_state, shaped_reward, terminated, truncated, info

    @staticmethod
    def encode(taxi_row: int, taxi_col: int, passenger: int, destination: int) -> int:
        return encode_state(taxi_row, taxi_col, passenger, destination)

    @staticmethod
    def decode(state: int) -> Tuple[int, int, int, int]:
        return decode_state(state)

    def render(self) -> str:
        return self.env.render()


def make_env(
    max_steps: int = DEFAULT_MAX_STEPS,
    seed: Optional[int] = None,
    prefer_gymnasium: bool = True,
):
    if prefer_gymnasium:
        try:
            import gymnasium as gym

            return GymTaxiEnvAdapter(
                gym.make("Taxi-v3", max_episode_steps=int(max_steps), render_mode="ansi")
            )
        except Exception:
            pass
    return LocalTaxiEnv(max_steps=max_steps, seed=seed)
