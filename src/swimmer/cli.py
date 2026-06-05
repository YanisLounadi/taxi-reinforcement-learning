"""CLI for the Swimmer bonus: train an agent and capture checkpoint videos."""

from __future__ import annotations

import argparse
from pathlib import Path

from swimmer.train import DEFAULT_N_BINS, train_swimmer

_AGENT_ALIASES = {
    "dqn": "swimmer-dqn",
    "swimmer-dqn": "swimmer-dqn",
    "td3": "swimmer-td3",
    "swimmer-td3": "swimmer-td3",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="swimmer-driver",
        description="Train deep RL agents on MuJoCo Swimmer-v5 with video checkpoints",
    )
    parser.add_argument(
        "agent",
        choices=sorted(_AGENT_ALIASES),
        help="Agent: 'dqn' (discretised deep Q-learning) or 'td3' (continuous)",
    )
    parser.add_argument(
        "-n", "--episodes", type=int, default=1000, help="Training episodes"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--bins",
        type=int,
        default=DEFAULT_N_BINS,
        help=f"DQN: levels per torque dim (default: {DEFAULT_N_BINS})",
    )
    parser.add_argument(
        "--no-video", action="store_true", help="Skip checkpoint video capture"
    )
    parser.add_argument(
        "--checkpoints",
        type=float,
        nargs="+",
        default=None,
        help="Fractions of training to snapshot (e.g. 0 0.25 0.5 1.0)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("swimmer_output"), help="Output dir"
    )
    parser.add_argument("--run-name", default=None, help="Override run id")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override per-episode step cap (default: 1000)",
    )

    hp = parser.add_argument_group("hyperparameters", "Override agent defaults")
    hp.add_argument("--lr", type=float, default=None)
    hp.add_argument("--gamma", type=float, default=None)
    hp.add_argument("--batch-size", type=int, default=None)
    hp.add_argument("--hidden-sizes", type=int, nargs="+", default=None)
    hp.add_argument("--epsilon-decay", type=float, default=None, help="DQN only")
    hp.add_argument("--tau", type=float, default=None, help="TD3 only")
    hp.add_argument("--start-steps", type=int, default=None, help="TD3 only")

    args = parser.parse_args(argv)
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.bins < 2:
        parser.error("--bins must be >= 2")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    agent_name = _AGENT_ALIASES[args.agent]

    hp_map = {
        "lr": args.lr,
        "gamma": args.gamma,
        "batch_size": args.batch_size,
        "hidden_sizes": args.hidden_sizes,
        "epsilon_decay": args.epsilon_decay,
        "tau": args.tau,
        "start_steps": args.start_steps,
    }
    hyperparams = {k: v for k, v in hp_map.items() if v is not None}

    train_swimmer(
        agent_name,
        episodes=args.episodes,
        seed=args.seed,
        n_bins=args.bins if agent_name == "swimmer-dqn" else None,
        hyperparams=hyperparams,
        output_dir=args.output_dir,
        run_name=args.run_name,
        record_video=not args.no_video,
        checkpoint_fractions=args.checkpoints,
        max_episode_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()
