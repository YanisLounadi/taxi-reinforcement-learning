import gymnasium as gym
env = gym.make("Taxi-v3")
print(env.observation_space.n, env.action_space.n)