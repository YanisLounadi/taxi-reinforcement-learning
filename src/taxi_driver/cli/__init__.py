from __future__ import annotations

import argparse
import random as stdlib_random
import sys
import time
from pathlib import Path

from taxi_driver.agents.base import BaseAgent
from taxi_driver.cli.display import replay_episode
from taxi_driver.core.config import AgentConfig
from taxi_driver.core.metrics import MetricsCollector
from taxi_driver.core.plotting import plot_training_progress
from taxi_driver.env.wrapper import create_env


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="taxi-driver",
        description="Train and test RL agents on Taxi-v3",
    )
    parser.add_argument(
        "algorithm",
        choices=BaseAgent.available_agents(),
        help="Algorithm to use",
    )
    parser.add_argument(
        "-n",
        "--train-episodes",
        type=int,
        default=10000,
        help="Number of training episodes (default: 10000)",
    )
    parser.add_argument(
        "-t",
        "--test-episodes",
        type=int,
        default=10,
        help="Number of testing episodes (default: 10)",
    )
    parser.add_argument(
        "--mode",
        choices=["user", "time-limited"],
        default="user",
        help="Execution mode (default: user)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=60.0,
        help="Time limit in seconds for time-limited mode (default: 60.0)",
    )
    parser.add_argument(
        "--load",
        type=Path,
        default=None,
        help="Path to a saved model to load (skips training)",
    )
    args = parser.parse_args(argv)

    # Input validation
    if args.train_episodes <= 0:
        parser.error("Number of training episodes must be positive")
    if args.test_episodes <= 0:
        parser.error("Number of testing episodes must be positive")
    if args.load is not None and not args.load.exists():
        print(f"Error: Model file not found: {args.load}", file=sys.stderr)
        sys.exit(1)

    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    agent_cls = BaseAgent.get_agent_class(args.algorithm)
    config = AgentConfig(seed=args.seed)
    env = create_env(seed=args.seed)
    agent = agent_cls(env, config)

    collector = MetricsCollector()
    train_result = None

    if args.load is not None:
        # Load mode: skip training
        print(f"Loading model from {args.load}...")
        try:
            agent.load(args.load)
        except (ValueError, FileNotFoundError) as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(2)
        print("Model loaded successfully.")
    elif args.mode == "time-limited":
        # Time-limited training
        print(f"Training {args.algorithm} agent for up to {args.time_limit}s...")
        episode_rewards: list[float] = []
        episode_steps: list[int] = []
        episode_losses: list[float] = []
        episode_epsilons: list[float] = []
        start = time.monotonic()
        episodes_done = 0

        try:
            while time.monotonic() - start < args.time_limit:
                result = agent.train(episodes=1)
                episode_rewards.extend(result.episode_rewards)
                episode_steps.extend(result.episode_steps)
                episode_losses.extend(result.episode_losses)
                episode_epsilons.extend(result.episode_epsilons)
                episodes_done += 1

                if episodes_done % 1000 == 0:
                    last_100 = episode_rewards[-100:]
                    mean = sum(last_100) / len(last_100)
                    elapsed = time.monotonic() - start
                    remaining = args.time_limit - elapsed
                    print(
                        f"  Episode {episodes_done} | "
                        f"Mean reward (last 100): {mean:.1f} | "
                        f"Elapsed: {elapsed:.1f}s | ETA: {remaining:.1f}s"
                    )
        except KeyboardInterrupt:
            print(f"\nTraining interrupted after {episodes_done} episodes.")

        training_time = time.monotonic() - start
        from taxi_driver.core.metrics import TrainResult

        train_result = TrainResult(
            episode_rewards=episode_rewards,
            episode_steps=episode_steps,
            training_time=training_time,
            episode_losses=episode_losses,
            episode_epsilons=episode_epsilons,
        )
        collector.record(args.algorithm, "train", train_result)
        print(f"Training completed in {training_time:.1f}s ({episodes_done} episodes)")
    else:
        # Standard training
        print(f"Training {args.algorithm} agent for {args.train_episodes} episodes...")
        try:
            train_result = _train_with_progress(
                agent, args.algorithm, args.train_episodes
            )
        except KeyboardInterrupt:
            print("\nTraining interrupted. Saving partial model...")
            model_path = Path(f"models/{args.algorithm}_seed{args.seed}.npz")
            agent.save(model_path)
            print(f"Partial model saved to {model_path}")
            # Create a partial train result for metrics
            from taxi_driver.core.metrics import TrainResult

            train_result = TrainResult(
                episode_rewards=[], episode_steps=[], training_time=0.0
            )

        if train_result is not None:
            collector.record(args.algorithm, "train", train_result)
            print(
                f"Training completed in {train_result.training_time:.1f}s "
                f"({len(train_result.episode_rewards)} episodes)"
            )

    # Testing
    print(f"\nTesting {args.algorithm} agent for {args.test_episodes} episodes...")
    test_result = agent.test(episodes=args.test_episodes)
    collector.record(args.algorithm, "test", test_result)

    # Summary
    training_time_str = (
        f"{train_result.training_time:.2f}s" if train_result else "N/A (loaded)"
    )
    print("\nResults:")
    print(f"  Mean reward:   {test_result.mean_reward:.2f}")
    print(f"  Mean steps:    {test_result.mean_steps:.2f}")
    print(f"  Success rate:  {test_result.success_rate * 100:.2f}%")
    print(f"  Training time: {training_time_str}")

    # Save model
    model_path = Path(f"models/{args.algorithm}_seed{args.seed}.npz")
    agent.save(model_path)
    print(f"\nModel saved to {model_path}")

    # Generate training progress plot
    if train_result is not None and len(train_result.episode_rewards) > 0:
        plot_path = Path(f"plots/{args.algorithm}_training.png")
        plot_training_progress(train_result, args.algorithm, plot_path)
        print(f"Training plot saved to {plot_path}")

    # User mode: replay a random episode
    if args.mode == "user" and test_result.episode_records:
        episode_idx = stdlib_random.randint(0, len(test_result.episode_records) - 1)
        record = test_result.episode_records[episode_idx]
        replay_env = create_env(render_mode="ansi", seed=args.seed)
        print(f"\n=== Replaying episode {episode_idx + 1} ===")
        replay_episode(record, replay_env)
        replay_env.close()

    env.close()


def _train_with_progress(agent, algorithm: str, episodes: int):
    """Train with progress reporting every 1000 episodes."""
    from taxi_driver.core.metrics import TrainResult

    all_rewards: list[float] = []
    all_steps: list[int] = []
    all_losses: list[float] = []
    all_epsilons: list[float] = []
    start = time.monotonic()
    chunk_size = min(100, episodes)
    report_every = max(chunk_size, 100)
    done = 0

    while done < episodes:
        batch = min(chunk_size, episodes - done)
        result = agent.train(episodes=batch)
        all_rewards.extend(result.episode_rewards)
        all_steps.extend(result.episode_steps)
        all_losses.extend(result.episode_losses)
        all_epsilons.extend(result.episode_epsilons)
        done += batch

        if done % report_every == 0 or done == episodes:
            last_100 = all_rewards[-100:]
            mean = sum(last_100) / len(last_100)
            elapsed = time.monotonic() - start
            eta = elapsed / done * (episodes - done) if done > 0 else 0.0
            print(
                f"  Episode {done}/{episodes} | "
                f"Mean reward (last 100): {mean:.1f} | "
                f"Elapsed: {elapsed:.1f}s | ETA: {eta:.1f}s"
            )

    training_time = time.monotonic() - start
    return TrainResult(
        episode_rewards=all_rewards,
        episode_steps=all_steps,
        training_time=training_time,
        episode_losses=all_losses,
        episode_epsilons=all_epsilons,
    )
