import os
from datetime import datetime

from random_baseline import evaluate_random_agent
from q_learning import run_q_learning_experiment, run_time_limited_experiment


def ensure_reports_dir() -> str:
    reports_dir = os.path.join(os.path.dirname(__file__), "reports")
    os.makedirs(reports_dir, exist_ok=True)
    return reports_dir


def try_import_matplotlib():
    try:
        import matplotlib.pyplot as plt

        return plt
    except Exception:
        return None


def save_graphs(reports_dir: str, random_metrics: dict, user_metrics: dict, limited_metrics: dict) -> dict:
    plt = try_import_matplotlib()
    paths = {}

    if plt is None:
        print("Matplotlib non installe: graphiques ignores.")
        return paths

    train_curve_path = os.path.join(reports_dir, "q_learning_train_rewards.png")
    plt.figure(figsize=(10, 4))
    plt.plot(user_metrics["train_rewards"], label="Q-Learning user", linewidth=1)
    plt.plot(limited_metrics["train_rewards"], label="Q-Learning time-limited", linewidth=1)
    plt.title("Training rewards per episode")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.legend()
    plt.tight_layout()
    plt.savefig(train_curve_path)
    plt.close()
    paths["train_curve"] = train_curve_path

    comparison_path = os.path.join(reports_dir, "methods_comparison.png")
    methods = ["Random", "Q-Learning user", "Q-Learning time-limited"]
    success_values = [
        random_metrics["success_rate"] * 100,
        user_metrics["success_rate"] * 100,
        limited_metrics["success_rate"] * 100,
    ]
    steps_values = [
        random_metrics["mean_steps"],
        user_metrics["mean_steps"],
        limited_metrics["mean_steps"],
    ]
    reward_values = [
        random_metrics["mean_reward"],
        user_metrics["mean_reward"],
        limited_metrics["mean_reward"],
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].bar(methods, success_values)
    axes[0].set_title("Success rate (%)")
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(methods, steps_values)
    axes[1].set_title("Mean steps")
    axes[1].tick_params(axis="x", rotation=20)

    axes[2].bar(methods, reward_values)
    axes[2].set_title("Mean reward")
    axes[2].tick_params(axis="x", rotation=20)

    fig.tight_layout()
    fig.savefig(comparison_path)
    plt.close(fig)
    paths["comparison"] = comparison_path

    return paths


def save_report_md(
    reports_dir: str,
    random_metrics: dict,
    user_metrics: dict,
    limited_metrics: dict,
    graph_paths: dict,
) -> str:
    report_path = os.path.join(reports_dir, "benchmark_report.md")

    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    rel_train = "q_learning_train_rewards.png" if "train_curve" in graph_paths else None
    rel_comp = "methods_comparison.png" if "comparison" in graph_paths else None

    content = f"""# Taxi-v3 Benchmark Report

Generated at: {created_at}

## Configuration

- Random baseline episodes: {random_metrics['episodes']}
- Q-Learning user train episodes: {user_metrics['train_episodes_completed']} (requested: {user_metrics['train_episodes_requested']})
- Q-Learning user test episodes: {user_metrics['episodes']}
- Q-Learning time-limited budget: {limited_metrics['time_budget_sec']:.2f}s
- Q-Learning time-limited completed train episodes: {limited_metrics['train_episodes_completed']}
- Q-Learning time-limited test episodes: {limited_metrics['episodes']}

## Results Summary

| Method | Mean reward | Mean steps | Success rate |
|---|---:|---:|---:|
| Random baseline | {random_metrics['mean_reward']:.2f} | {random_metrics['mean_steps']:.2f} | {random_metrics['success_rate'] * 100:.2f}% |
| Q-Learning user | {user_metrics['mean_reward']:.2f} | {user_metrics['mean_steps']:.2f} | {user_metrics['success_rate'] * 100:.2f}% |
| Q-Learning time-limited | {limited_metrics['mean_reward']:.2f} | {limited_metrics['mean_steps']:.2f} | {limited_metrics['success_rate'] * 100:.2f}% |

## Interpretation

- The random baseline is expected to perform poorly, with many unnecessary actions.
- Q-Learning learns an efficient policy, drastically reducing steps and improving rewards.
- The time-limited mode shows the best policy achievable under a fixed compute budget.

## Graphs

"""

    if rel_train:
        content += f"![Training rewards]({rel_train})\n\n"
    else:
        content += "Training rewards graph unavailable (matplotlib not installed).\n\n"

    if rel_comp:
        content += f"![Methods comparison]({rel_comp})\n"
    else:
        content += "Methods comparison graph unavailable (matplotlib not installed).\n"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(content)

    return report_path


def print_metrics(title: str, metrics: dict) -> None:
    print(f"\n=== {title} ===")
    print(f"Mean reward: {metrics['mean_reward']:.2f}")
    print(f"Mean steps: {metrics['mean_steps']:.2f}")
    print(f"Success rate: {metrics['success_rate'] * 100:.2f}%")


def run_full_benchmark() -> None:
    print("\n--- Full benchmark: Random vs Q-Learning user vs Q-Learning time-limited ---")

    random_episodes = int(input("Random baseline episodes (ex: 1000): ").strip())
    train_episodes = int(input("Q-Learning user train episodes (ex: 5000): ").strip())
    test_episodes = int(input("Q-Learning test episodes (ex: 1000): ").strip())
    max_steps = int(input("Max steps per episode (ex: 200): ").strip())

    print("\nQ-Learning user params:")
    alpha = float(input("Alpha (ex: 0.1): ").strip())
    gamma = float(input("Gamma (ex: 0.99): ").strip())
    epsilon = float(input("Initial epsilon (ex: 1.0): ").strip())
    epsilon_decay = float(input("Epsilon decay (ex: 0.995): ").strip())
    min_epsilon = float(input("Min epsilon (ex: 0.05): ").strip())

    time_budget_sec = float(input("Time-limited budget in seconds (ex: 30): ").strip())

    random_metrics = evaluate_random_agent(random_episodes, max_steps=max_steps, verbose=False)
    user_metrics = run_q_learning_experiment(
        train_episodes=train_episodes,
        test_episodes=test_episodes,
        max_steps=max_steps,
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        min_epsilon=min_epsilon,
        verbose=False,
    )
    limited_metrics = run_time_limited_experiment(
        time_limit_sec=time_budget_sec,
        test_episodes=test_episodes,
        max_steps=max_steps,
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        min_epsilon=min_epsilon,
        verbose=False,
    )

    print_metrics("Random baseline", random_metrics)
    print_metrics("Q-Learning user", user_metrics)
    print_metrics("Q-Learning time-limited", limited_metrics)

    reports_dir = ensure_reports_dir()
    graph_paths = save_graphs(reports_dir, random_metrics, user_metrics, limited_metrics)
    report_path = save_report_md(reports_dir, random_metrics, user_metrics, limited_metrics, graph_paths)

    print(f"\nReport generated: {report_path}")
    if graph_paths:
        print("Graphs generated in reports folder.")


def run_user_q_learning() -> None:
    train_episodes = int(input("Train episodes (ex: 5000): ").strip())
    test_episodes = int(input("Test episodes (ex: 1000): ").strip())
    max_steps = int(input("Max steps per episode (ex: 200): ").strip())

    alpha = float(input("Alpha / learning rate (ex: 0.1): ").strip())
    gamma = float(input("Gamma / discount factor (ex: 0.99): ").strip())
    epsilon = float(input("Initial epsilon (ex: 1.0): ").strip())
    epsilon_decay = float(input("Epsilon decay (ex: 0.995): ").strip())
    min_epsilon = float(input("Min epsilon (ex: 0.05): ").strip())

    metrics = run_q_learning_experiment(
        train_episodes=train_episodes,
        test_episodes=test_episodes,
        max_steps=max_steps,
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        min_epsilon=min_epsilon,
        verbose=True,
    )
    del metrics


def run_time_limited_q_learning() -> None:
    time_budget_sec = float(input("Time budget in seconds (ex: 30): ").strip())
    test_episodes = int(input("Test episodes (ex: 1000): ").strip())
    max_steps = int(input("Max steps per episode (ex: 200): ").strip())

    print("\nUsing optimized default params for Taxi-v3:")
    alpha = 0.1
    gamma = 0.99
    epsilon = 1.0
    epsilon_decay = 0.995
    min_epsilon = 0.05
    print(f"alpha={alpha}, gamma={gamma}, epsilon={epsilon}, epsilon_decay={epsilon_decay}, min_epsilon={min_epsilon}")

    metrics = run_time_limited_experiment(
        time_limit_sec=time_budget_sec,
        test_episodes=test_episodes,
        max_steps=max_steps,
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        min_epsilon=min_epsilon,
        verbose=True,
    )
    del metrics


def run_random_mode() -> None:
    num_episodes = int(input("Number of episodes to evaluate (ex: 1000): ").strip())
    max_steps = int(input("Max steps per episode (ex: 200): ").strip())

    metrics = evaluate_random_agent(num_episodes=num_episodes, max_steps=max_steps, verbose=True)
    del metrics


def main() -> None:
    print("\nTaxi-v3 project launcher")
    print("1) Random baseline")
    print("2) Q-Learning user mode")
    print("3) Q-Learning time-limited mode")
    print("4) Full benchmark + report (.md + graphs)")

    choice = input("Choose a mode (1/2/3/4): ").strip()

    if choice == "1":
        run_random_mode()
    elif choice == "2":
        run_user_q_learning()
    elif choice == "3":
        run_time_limited_q_learning()
    elif choice == "4":
        run_full_benchmark()
    else:
        print("Invalid choice. Please run again and select 1, 2, 3 or 4.")


if __name__ == "__main__":
    main()
