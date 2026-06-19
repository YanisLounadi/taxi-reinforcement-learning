"""Single source of truth for run-level defaults shared between the benchmark
CLI (``python -m taxi_driver.benchmark``) and the Streamlit dashboard's Launch
page.

Hyperparameter defaults themselves live in each agent's ``__init__`` as
``hp.get(key, default)`` fallbacks — this module exposes :func:`snapshot_hyperparams`
to read them by instantiating an agent, so there is never a parallel copy of
those values to keep in sync.
"""

from __future__ import annotations

# Ordered from simplest to most complex — the narrative order used everywhere.
DEFAULT_AGENTS: list[str] = ["random", "montecarlo", "sarsa", "qlearning", "dqn"]
DEFAULT_SEED: int = 42
DEFAULT_SEEDS: list[int] = [42, 123, 456, 789, 1337]
DEFAULT_TRAIN_EPISODES: int = 10_000
DEFAULT_TEST_EPISODES: int = 100
DEFAULT_EVAL_MODE: str = "sampled"
EVAL_MODES: tuple[str, ...] = ("sampled", "exhaustive")

# Evaluation must not depend on where the training run left the env's PRNG
# stream, so test() re-seeds with a seed derived from the training seed.
# The offset keeps the two streams distinct for any plausible seed choice.
EVAL_SEED_OFFSET: int = 10_000

# Attributes considered "hyperparameters" for snapshotting and display.
HYPERPARAM_KEYS: tuple[str, ...] = (
    "alpha",
    "gamma",
    "epsilon",
    "epsilon_min",
    "epsilon_decay",
    "lr",
    "batch_size",
    "replay_buffer_size",
    "target_update_freq",
    "target_update_freq_steps",
    "double_dqn",
    "hidden_sizes",
)


def snapshot_hyperparams(agent) -> dict:
    """Extract effective hyperparameters from an instantiated agent.

    Returns only keys present on the agent with a non-``None`` value. Lists
    and tuples are copied to plain lists so the result is JSON-serializable.
    """
    snapshot: dict = {}
    for key in HYPERPARAM_KEYS:
        value = getattr(agent, key, None)
        if value is None:
            continue
        if isinstance(value, list | tuple):
            snapshot[key] = list(value)
        else:
            snapshot[key] = value
    return snapshot
