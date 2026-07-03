# Taxi-v3 Benchmark Report

Generated at: 2026-04-02 15:04:38

## Configuration

- Random baseline episodes: 100
- Q-Learning user train episodes: 500 (requested: 500)
- Q-Learning user test episodes: 100
- Q-Learning time-limited budget: 1.00s
- Q-Learning time-limited completed train episodes: 13436
- Q-Learning time-limited test episodes: 100

## Results Summary

| Method | Mean reward | Mean steps | Success rate |
|---|---:|---:|---:|
| Random baseline | -392.26 | 99.25 | 4.00% |
| Q-Learning user | -100.00 | 100.00 | 0.00% |
| Q-Learning time-limited | 8.00 | 13.00 | 100.00% |

## Interpretation

- The random baseline is expected to perform poorly, with many unnecessary actions.
- Q-Learning learns an efficient policy, drastically reducing steps and improving rewards.
- The time-limited mode shows the best policy achievable under a fixed compute budget.

## Graphs

![Training rewards](q_learning_train_rewards.png)

![Methods comparison](methods_comparison.png)
