import random
import time
from typing import List

import gymnasium as gym


def argmax(values: List[float]) -> int:
    """Return index of max value (first max if tie)."""
    best_idx = 0
    best_val = values[0]

    for idx, value in enumerate(values[1:], start=1):
        if value > best_val:
            best_val = value
            best_idx = idx

    return best_idx


def choose_action(q_table: List[List[float]], state: int, epsilon: float, action_count: int) -> int:
    """Epsilon-greedy action selection."""
    if random.random() < epsilon:
        return random.randrange(action_count)
    return argmax(q_table[state])


def train_q_learning(
    env: gym.Env,
    train_episodes: int,
    max_steps: int,
    alpha: float,
    gamma: float,
    epsilon: float,
    epsilon_decay: float,
    min_epsilon: float,
) -> tuple[List[List[float]], List[float], int]:
    """Train Q-learning and return (q_table, rewards_history)."""
    state_count = env.observation_space.n
    action_count = env.action_space.n

    q_table = [[0.0 for _ in range(action_count)] for _ in range(state_count)]
    rewards_history = []

    completed_episodes = 0

    for _ in range(train_episodes):
        state, info = env.reset()
        del info

        total_reward = 0.0

        for _step in range(max_steps):
            action = choose_action(q_table, state, epsilon, action_count)
            next_state, reward, terminated, truncated, info = env.step(action)
            del info

            best_next_action = argmax(q_table[next_state])
            td_target = reward + gamma * q_table[next_state][best_next_action]
            td_error = td_target - q_table[state][action]
            q_table[state][action] += alpha * td_error

            total_reward += reward
            state = next_state

            if terminated or truncated:
                break

        rewards_history.append(total_reward)
        epsilon = max(min_epsilon, epsilon * epsilon_decay)
        completed_episodes += 1

    return q_table, rewards_history, completed_episodes


def train_q_learning_time_limited(
    env: gym.Env,
    time_limit_sec: float,
    max_steps: int,
    alpha: float,
    gamma: float,
    epsilon: float,
    epsilon_decay: float,
    min_epsilon: float,
) -> tuple[List[List[float]], List[float], int]:
    """Train Q-learning until the time budget is reached."""
    state_count = env.observation_space.n
    action_count = env.action_space.n

    q_table = [[0.0 for _ in range(action_count)] for _ in range(state_count)]
    rewards_history = []
    completed_episodes = 0

    start = time.perf_counter()

    while (time.perf_counter() - start) < time_limit_sec:
        state, info = env.reset()
        del info

        total_reward = 0.0

        for _step in range(max_steps):
            action = choose_action(q_table, state, epsilon, action_count)
            next_state, reward, terminated, truncated, info = env.step(action)
            del info

            best_next_action = argmax(q_table[next_state])
            td_target = reward + gamma * q_table[next_state][best_next_action]
            td_error = td_target - q_table[state][action]
            q_table[state][action] += alpha * td_error

            total_reward += reward
            state = next_state

            if terminated or truncated:
                break

        rewards_history.append(total_reward)
        epsilon = max(min_epsilon, epsilon * epsilon_decay)
        completed_episodes += 1

    return q_table, rewards_history, completed_episodes


def run_greedy_episode(env: gym.Env, q_table: List[List[float]], max_steps: int) -> tuple[float, int, bool]:
    """Run one test episode with greedy policy."""
    state, info = env.reset()
    del info

    total_reward = 0.0

    for step in range(1, max_steps + 1):
        action = argmax(q_table[state])
        next_state, reward, terminated, truncated, info = env.step(action)
        del info

        total_reward += reward
        state = next_state

        if terminated:
            return total_reward, step, True

        if truncated:
            return total_reward, step, False

    return total_reward, max_steps, False


def evaluate_policy(
    env: gym.Env,
    q_table: List[List[float]],
    test_episodes: int,
    max_steps: int,
    verbose: bool = True,
) -> dict:
    """Evaluate a trained policy and return summary metrics."""
    rewards = []
    steps_list = []
    successes = 0

    for _ in range(test_episodes):
        total_reward, steps, success = run_greedy_episode(env, q_table, max_steps)
        rewards.append(total_reward)
        steps_list.append(steps)
        successes += int(success)

    mean_reward = sum(rewards) / len(rewards)
    mean_steps = sum(steps_list) / len(steps_list)
    success_rate = successes / test_episodes

    metrics = {
        "episodes": test_episodes,
        "mean_reward": mean_reward,
        "mean_steps": mean_steps,
        "success_rate": success_rate,
        "rewards": rewards,
        "steps": steps_list,
    }

    if verbose:
        print("\n=== Q-Learning Test Results ===")
        print(f"Episodes: {test_episodes}")
        print(f"Mean reward: {mean_reward:.2f}")
        print(f"Mean steps: {mean_steps:.2f}")
        print(f"Success rate: {success_rate * 100:.2f}%")

    return metrics


def run_q_learning_experiment(
    train_episodes: int,
    test_episodes: int,
    max_steps: int,
    alpha: float,
    gamma: float,
    epsilon: float,
    epsilon_decay: float,
    min_epsilon: float,
    verbose: bool = True,
) -> dict:
    """Train and evaluate Q-learning with fixed training episodes."""
    env = gym.make("Taxi-v3")

    start = time.perf_counter()
    q_table, rewards_history, completed_episodes = train_q_learning(
        env=env,
        train_episodes=train_episodes,
        max_steps=max_steps,
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        min_epsilon=min_epsilon,
    )
    training_time_sec = time.perf_counter() - start

    eval_metrics = evaluate_policy(
        env,
        q_table,
        test_episodes=test_episodes,
        max_steps=max_steps,
        verbose=verbose,
    )

    env.close()

    if verbose:
        final_train_reward = rewards_history[-1] if rewards_history else 0.0
        print("\nTraining finished.")
        print(f"Completed training episodes: {completed_episodes}")
        print(f"Training time (s): {training_time_sec:.2f}")
        print(f"Last training episode reward: {final_train_reward:.2f}")

    eval_metrics.update(
        {
            "method": "q_learning_user",
            "train_episodes_requested": train_episodes,
            "train_episodes_completed": completed_episodes,
            "max_steps": max_steps,
            "training_time_sec": training_time_sec,
            "train_rewards": rewards_history,
            "params": {
                "alpha": alpha,
                "gamma": gamma,
                "epsilon": epsilon,
                "epsilon_decay": epsilon_decay,
                "min_epsilon": min_epsilon,
            },
        }
    )

    return eval_metrics


def run_time_limited_experiment(
    time_limit_sec: float,
    test_episodes: int,
    max_steps: int,
    alpha: float = 0.1,
    gamma: float = 0.99,
    epsilon: float = 1.0,
    epsilon_decay: float = 0.995,
    min_epsilon: float = 0.05,
    verbose: bool = True,
) -> dict:
    """Train and evaluate Q-learning with a time budget."""
    env = gym.make("Taxi-v3")

    start = time.perf_counter()
    q_table, rewards_history, completed_episodes = train_q_learning_time_limited(
        env=env,
        time_limit_sec=time_limit_sec,
        max_steps=max_steps,
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        min_epsilon=min_epsilon,
    )
    training_time_sec = time.perf_counter() - start

    eval_metrics = evaluate_policy(
        env,
        q_table,
        test_episodes=test_episodes,
        max_steps=max_steps,
        verbose=verbose,
    )

    env.close()

    if verbose:
        final_train_reward = rewards_history[-1] if rewards_history else 0.0
        print("\nTime-limited training finished.")
        print(f"Time budget (s): {time_limit_sec:.2f}")
        print(f"Completed training episodes: {completed_episodes}")
        print(f"Actual training time (s): {training_time_sec:.2f}")
        print(f"Last training episode reward: {final_train_reward:.2f}")

    eval_metrics.update(
        {
            "method": "q_learning_time_limited",
            "time_budget_sec": time_limit_sec,
            "train_episodes_completed": completed_episodes,
            "max_steps": max_steps,
            "training_time_sec": training_time_sec,
            "train_rewards": rewards_history,
            "params": {
                "alpha": alpha,
                "gamma": gamma,
                "epsilon": epsilon,
                "epsilon_decay": epsilon_decay,
                "min_epsilon": min_epsilon,
            },
        }
    )

    return eval_metrics


def main() -> None:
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


if __name__ == "__main__":
    main()
