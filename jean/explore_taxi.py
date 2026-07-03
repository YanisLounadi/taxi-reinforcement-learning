import gymnasium as gym
import time

env = gym.make("Taxi-v3", render_mode="ansi")

state, info = env.reset()
print("Etat initial :", state)
print(env.render())

for step in range(5):
    action = env.action_space.sample()
    next_state, reward, terminated, truncated, info = env.step(action)

    print("Step :", step)
    print("Action :", action)
    print("Reward :", reward)
    print("Next state :", next_state)
    print(env.render())

    state = next_state
    time.sleep(1)

    if terminated or truncated:
        print("Episode termine")
        break

env.close()