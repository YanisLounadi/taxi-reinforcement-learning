from __future__ import annotations

import gymnasium as gym

# Taxi-v3 has 500 encoded states but only 300 valid start states: 25 taxi
# positions x 4 passenger depots (never in the taxi at reset) x 4 destinations,
# minus the combinations where passenger and destination coincide.
N_INITIAL_STATES = 300


def create_env(render_mode: str | None = None, seed: int | None = None) -> gym.Env:
    """Create and return a Gymnasium Taxi-v3 environment."""
    env = gym.make("Taxi-v3", render_mode=render_mode)
    if seed is not None:
        env.reset(seed=seed)
        # action_space has its own RNG (used by the random agent's sample());
        # without this the "random" baseline is not reproducible.
        env.action_space.seed(seed)
    return env


def decode_state(state: int) -> tuple[int, int, int, int]:
    """Decode a Taxi-v3 state into (taxi_row, taxi_col, passenger_loc, dest).

    Pure inverse of ``Taxi.encode`` — usable without instantiating an env
    (e.g. by the dashboard when mapping evaluation results to the grid).
    """
    dest = state % 4
    state //= 4
    pass_loc = state % 5
    state //= 5
    col = state % 5
    row = state // 5
    return row, col, pass_loc, dest


def valid_initial_states() -> list[int]:
    """Enumerate the 300 valid Taxi-v3 start states, in encoding order.

    Mirrors ``Taxi.encode``: ((row * 5 + col) * 5 + pass_loc) * 4 + dest,
    with pass_loc in 0..3 (a depot, never 4 = in taxi) and dest != pass_loc —
    the exact constraints Taxi-v3 applies when sampling reset() states.
    """
    states: list[int] = []
    for row in range(5):
        for col in range(5):
            for pass_loc in range(4):
                for dest in range(4):
                    if pass_loc != dest:
                        states.append(((row * 5 + col) * 5 + pass_loc) * 4 + dest)
    return states
