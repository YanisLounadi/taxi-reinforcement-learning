import gymnasium as gym


def run_random_episode(env: gym.Env, max_steps: int = 200) -> tuple[float, int, bool]:
    """Run one episode with random actions and return (total_reward, steps, success)."""
    state, info = env.reset()
    del state, info  # Not used by a random policy

    total_reward = 0.0

    for step in range(1, max_steps + 1):
        action = env.action_space.sample()
        next_state, reward, terminated, truncated, info = env.step(action)
        del next_state, info

        total_reward += reward

        if terminated:
            return total_reward, step, True

        if truncated:
            return total_reward, step, False

    # Safety return if episode did not end before max_steps
    return total_reward, max_steps, False


def evaluate_random_agent(num_episodes: int, max_steps: int = 200, verbose: bool = True) -> dict:
    """Evaluate random policy on Taxi-v3 and return metrics."""
    env = gym.make("Taxi-v3")

    rewards = []
    steps_list = []
    successes = 0

    for _ in range(num_episodes):
        total_reward, steps, success = run_random_episode(env, max_steps=max_steps)
        rewards.append(total_reward)
        steps_list.append(steps)
        successes += int(success)

    env.close()

    mean_reward = sum(rewards) / len(rewards)
    mean_steps = sum(steps_list) / len(steps_list)
    success_rate = successes / num_episodes

    metrics = {
        "method": "random",
        "episodes": num_episodes,
        "mean_reward": mean_reward,
        "mean_steps": mean_steps,
        "success_rate": success_rate,
        "rewards": rewards,
        "steps": steps_list,
    }

    if verbose:
        print("\n=== Random Baseline Results ===")
        print(f"Episodes: {num_episodes}")
        print(f"Mean reward: {mean_reward:.2f}")
        print(f"Mean steps: {mean_steps:.2f}")
        print(f"Success rate: {success_rate * 100:.2f}%")

    return metrics


def main() -> None:
    num_episodes = int(input("Number of episodes to evaluate (ex: 1000): ").strip())
    max_steps = int(input("Max steps per episode (ex: 200): ").strip())

    evaluate_random_agent(num_episodes=num_episodes, max_steps=max_steps, verbose=True)


if __name__ == "__main__":
    main()
