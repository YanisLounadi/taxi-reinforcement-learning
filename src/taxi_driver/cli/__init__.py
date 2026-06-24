from __future__ import annotations

import argparse
import random as stdlib_random
import sys
import time
from pathlib import Path

from taxi_driver.agents.base import BaseAgent
from taxi_driver.cli.display import replay_episode
from taxi_driver.core.config import AgentConfig
from taxi_driver.core.defaults import DEFAULT_EVAL_MODE, DEFAULT_SEED, EVAL_MODES
from taxi_driver.core.metrics import MetricsCollector
from taxi_driver.core.plotting import plot_training_progress
from taxi_driver.env.wrapper import create_env


def _first_token(argv: list[str] | None) -> str | None:
    args = argv if argv is not None else sys.argv[1:]
    return args[0] if args else None


def _is_benchmark(argv: list[str] | None) -> bool:
    """Check if the first positional argument is 'benchmark'."""
    return _first_token(argv) == "benchmark"


def _is_sweep(argv: list[str] | None) -> bool:
    """Check if the first positional argument is 'sweep'."""
    return _first_token(argv) == "sweep"


def _parse_benchmark_args(argv: list[str] | None = None) -> argparse.Namespace:
    args = argv if argv is not None else sys.argv[1:]
    # Strip leading "benchmark" token
    if args and args[0] == "benchmark":
        args = args[1:]

    parser = argparse.ArgumentParser(
        prog="taxi-driver benchmark",
        description="Run comparative benchmark of all RL agents on Taxi-v3",
    )
    parser.add_argument(
        "--agents", nargs="+", default=None, help="Agents to benchmark (default: all)"
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=None, help="Seeds to use"
    )
    parser.add_argument(
        "--train-episodes", type=int, default=None, help="Training episodes per run"
    )
    parser.add_argument(
        "--test-episodes", type=int, default=None, help="Test episodes per run"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None, help="Output directory"
    )
    parser.add_argument("--run-name", default=None, help="Override run id")
    parser.add_argument(
        "--eval-mode",
        choices=EVAL_MODES,
        default=None,
        help="Evaluation mode: sampled episodes or all 300 initial states",
    )
    parser.add_argument(
        "--hp-json",
        default=None,
        help='Per-agent hyperparam overrides as JSON, e.g. \'{"dqn":{"lr":0.001}}\'',
    )
    ns = parser.parse_args(args)
    ns.command = "benchmark"
    return ns


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    if _is_benchmark(argv):
        return _parse_benchmark_args(argv)
    if _is_sweep(argv):
        args = argv if argv is not None else sys.argv[1:]
        ns = argparse.Namespace(command="sweep", sweep_argv=args[1:])
        return ns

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
        default=DEFAULT_SEED,
        help=f"Random seed (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--eval-seed",
        type=int,
        default=None,
        help=(
            "Seed for the evaluation phase (default: seed + 10000). Kept "
            "separate from --seed so test start states do not depend on "
            "training length"
        ),
    )
    parser.add_argument(
        "--eval-mode",
        choices=EVAL_MODES,
        default=DEFAULT_EVAL_MODE,
        help=(
            "'sampled' evaluates on --test-episodes random start states; "
            "'exhaustive' evaluates once from each of the 300 valid start "
            "states (ignores --test-episodes)"
        ),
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
    # Hyperparameters (all optional, None = agent default)
    hp = parser.add_argument_group("hyperparameters", "Tune algorithm parameters")
    hp.add_argument("--alpha", type=float, default=None, help="Learning rate")
    hp.add_argument("--gamma", type=float, default=None, help="Discount factor")
    hp.add_argument("--epsilon", type=float, default=None, help="Initial epsilon")
    hp.add_argument("--epsilon-min", type=float, default=None, help="Min epsilon")
    hp.add_argument("--epsilon-decay", type=float, default=None, help="Decay rate")
    hp.add_argument("--lr", type=float, default=None, help="Learning rate (DQN)")
    hp.add_argument("--batch-size", type=int, default=None, help="Batch size")
    hp.add_argument(
        "--replay-buffer-size",
        type=int,
        default=None,
        help="Replay buffer size",
    )
    hp.add_argument(
        "--target-update-freq",
        type=int,
        default=None,
        help="Target net update freq",
    )
    hp.add_argument(
        "--hidden-sizes",
        type=int,
        nargs="+",
        default=None,
        help="Hidden layer sizes",
    )

    args = parser.parse_args(argv)
    args.command = "run"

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

    if args.command == "benchmark":
        from taxi_driver.benchmark import main as benchmark_main

        # Forward only the args that were explicitly set
        bm_argv: list[str] = []
        if args.agents is not None:
            bm_argv += ["--agents"] + args.agents
        if args.seeds is not None:
            bm_argv += ["--seeds"] + [str(s) for s in args.seeds]
        if args.train_episodes is not None:
            bm_argv += ["--train-episodes", str(args.train_episodes)]
        if args.test_episodes is not None:
            bm_argv += ["--test-episodes", str(args.test_episodes)]
        if args.output_dir is not None:
            bm_argv += ["--output-dir", str(args.output_dir)]
        if args.run_name is not None:
            bm_argv += ["--run-name", args.run_name]
        if args.eval_mode is not None:
            bm_argv += ["--eval-mode", args.eval_mode]
        if args.hp_json is not None:
            bm_argv += ["--hp-json", args.hp_json]
        benchmark_main(bm_argv)
        return

    if args.command == "sweep":
        from taxi_driver.sweep import main as sweep_main

        sweep_main(args.sweep_argv)
        return

    agent_cls = BaseAgent.get_agent_class(args.algorithm)

    # Build hyperparams from CLI flags
    hp_map = {
        "alpha": args.alpha,
        "gamma": args.gamma,
        "epsilon": args.epsilon,
        "epsilon_min": args.epsilon_min,
        "epsilon_decay": args.epsilon_decay,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "replay_buffer_size": args.replay_buffer_size,
        "target_update_freq": args.target_update_freq,
        "hidden_sizes": args.hidden_sizes,
    }
    hyperparams = {k: v for k, v in hp_map.items() if v is not None}
    config = AgentConfig(
        seed=args.seed, hyperparams=hyperparams, eval_seed=args.eval_seed
    )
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
        from collections import deque

        from tqdm import tqdm

        episode_rewards: list[float] = []
        episode_steps: list[int] = []
        episode_losses: list[float | None] = []
        episode_epsilons: list[float] = []
        episode_successes: list[bool] = []
        recent_rewards: deque[float] = deque(maxlen=100)
        start = time.monotonic()
        episodes_done = 0

        bar = tqdm(
            desc=f"Training {args.algorithm} ({args.time_limit:.0f}s)",
            unit="ep",
            dynamic_ncols=True,
        )
        try:
            while time.monotonic() - start < args.time_limit:
                result = agent.train(episodes=1)
                episode_rewards.extend(result.episode_rewards)
                episode_steps.extend(result.episode_steps)
                episode_losses.extend(result.episode_losses)
                episode_epsilons.extend(result.episode_epsilons)
                episode_successes.extend(result.episode_successes)
                episodes_done += 1

                recent_rewards.append(result.episode_rewards[0])
                remaining = args.time_limit - (time.monotonic() - start)
                postfix = {
                    "reward": f"{sum(recent_rewards) / len(recent_rewards):.1f}",
                    "left": f"{remaining:.0f}s",
                }
                bar.set_postfix(postfix, refresh=False)
                bar.update(1)
        except KeyboardInterrupt:
            pass
        finally:
            bar.close()

        training_time = time.monotonic() - start
        from taxi_driver.core.metrics import TrainResult

        train_result = TrainResult(
            episode_rewards=episode_rewards,
            episode_steps=episode_steps,
            training_time=training_time,
            episode_losses=episode_losses,
            episode_epsilons=episode_epsilons,
            episode_successes=episode_successes,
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
    if args.eval_mode == "exhaustive":
        print(f"\nTesting {args.algorithm} agent on all 300 initial states...")
        test_result = agent.test_exhaustive()
    else:
        print(f"\nTesting {args.algorithm} agent for {args.test_episodes} episodes...")
        test_result = agent.test(episodes=args.test_episodes)
    collector.record(args.algorithm, "test", test_result)

    # Summary
    training_time_str = (
        f"{train_result.training_time:.2f}s" if train_result else "N/A (loaded)"
    )
    print("\nResults:")
    if args.eval_mode == "exhaustive":
        n = len(test_result.episode_rewards)
        print(f"  Coverage:      {n}/300 initial states")
    print(f"  Mean reward:   {test_result.mean_reward:.2f}")
    print(f"  Mean steps:    {test_result.mean_steps:.2f}")
    print(f"  Success rate:  {test_result.success_rate * 100:.2f}%")
    if test_result.mean_steps_success is not None:
        print(f"  Steps (successful episodes): {test_result.mean_steps_success:.2f}")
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

    # User mode: replay a random episode (seeded so reruns replay the same one)
    if args.mode == "user" and test_result.episode_records:
        replay_rng = stdlib_random.Random(args.seed)
        episode_idx = replay_rng.randint(0, len(test_result.episode_records) - 1)
        record = test_result.episode_records[episode_idx]
        replay_env = create_env(render_mode="ansi", seed=args.seed)
        print(f"\n=== Replaying episode {episode_idx + 1} ===")
        replay_episode(record, replay_env)
        replay_env.close()

    env.close()


def _train_with_progress(agent, algorithm: str, episodes: int):
    """Train with a live tqdm progress bar (single-line, instant updates)."""
    from collections import deque

    from tqdm import tqdm

    from taxi_driver.core.callbacks import EpisodeMetrics

    recent_rewards: deque[float] = deque(maxlen=100)

    bar = tqdm(
        total=episodes,
        desc=f"Training {algorithm}",
        unit="ep",
        dynamic_ncols=True,
    )

    def on_episode(m: EpisodeMetrics) -> None:
        recent_rewards.append(m.reward)
        mean = sum(recent_rewards) / len(recent_rewards)
        postfix: dict[str, str] = {
            "reward": f"{mean:.1f}",
            "ε": f"{m.epsilon:.3f}",
        }
        if m.loss is not None:
            postfix["loss"] = f"{m.loss:.4f}"
        bar.set_postfix(postfix, refresh=False)
        bar.update(1)

    result = agent.train(episodes=episodes, on_episode=on_episode)
    bar.close()
    return result
