import gymnasium as gym
import numpy as np
from tqdm import tqdm
import time

class BruteForceAgent:
    def __init__(self, max_steps_per_episode=500):
        self.max_steps_per_episode = max_steps_per_episode
        self.env = gym.make('Taxi-v3')
    
    def choose_action(self, state):
        return self.env.action_space.sample()
    
    def train(self, num_episodes):
        print(f"\n🎲 Entraînement Brute Force sur {num_episodes} épisodes...")
        print("⚠️  Cet algorithme choisit des actions aléatoires (pas d'apprentissage)")
        
        steps_per_episode = []
        rewards_per_episode = []
        
        start_time = time.time()
        
        for episode in tqdm(range(num_episodes), desc="Entraînement"):
            state, _ = self.env.reset()
            total_reward = 0
            steps = 0
            done = False
            
            while not done and steps < self.max_steps_per_episode:
                action = self.choose_action(state)
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                
                total_reward += reward
                state = next_state
                steps += 1
            
            steps_per_episode.append(steps)
            rewards_per_episode.append(total_reward)
        
        execution_time = time.time() - start_time
        
        return {
            'steps_per_episode': steps_per_episode,
            'rewards_per_episode': rewards_per_episode,
            'avg_steps': np.mean(steps_per_episode),
            'avg_reward': np.mean(rewards_per_episode),
            'execution_time': execution_time
        }
    
    def test(self, num_episodes):
        print(f"\n🧪 Test Brute Force sur {num_episodes} épisodes...")
        
        steps_per_episode = []
        rewards_per_episode = []
        
        start_time = time.time()
        
        for episode in tqdm(range(num_episodes), desc="Test"):
            state, _ = self.env.reset()
            total_reward = 0
            steps = 0
            done = False
            
            while not done and steps < self.max_steps_per_episode:
                action = self.choose_action(state)
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                
                total_reward += reward
                state = next_state
                steps += 1
            
            steps_per_episode.append(steps)
            rewards_per_episode.append(total_reward)
        
        execution_time = time.time() - start_time
        
        return {
            'steps_per_episode': steps_per_episode,
            'rewards_per_episode': rewards_per_episode,
            'avg_steps': np.mean(steps_per_episode),
            'avg_reward': np.mean(rewards_per_episode),
            'execution_time': execution_time
        }
    
    def display_episode(self):
        print("\n🎬 Affichage d'un épisode Brute Force...")
        env = gym.make('Taxi-v3', render_mode='human')
        state, _ = env.reset()
        done = False
        steps = 0
        total_reward = 0
        
        while not done and steps < self.max_steps_per_episode:
            action = env.action_space.sample()
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
            steps += 1
            time.sleep(0.1)
        
        env.close()
        print(f"✅ Épisode terminé en {steps} étapes avec une récompense de {total_reward}")
    
    def close(self):
        self.env.close()
