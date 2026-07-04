import gymnasium as gym
import numpy as np
from tqdm import tqdm
import time
import pickle

class QLearningAgent:
    def __init__(self, learning_rate=0.7, discount_factor=0.95, epsilon=1.0, 
                 epsilon_decay=0.9995, epsilon_min=0.01, max_steps_per_episode=500):
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.max_steps_per_episode = max_steps_per_episode
        
        self.env = gym.make('Taxi-v3')
        self.q_table = np.zeros([self.env.observation_space.n, self.env.action_space.n])
    
    def choose_action(self, state, training=True):
        if training and np.random.random() < self.epsilon:
            return self.env.action_space.sample()
        else:
            return np.argmax(self.q_table[state])
    
    def update_q_table(self, state, action, reward, next_state):
        current_q = self.q_table[state, action]
        max_next_q = np.max(self.q_table[next_state])
        new_q = current_q + self.learning_rate * (reward + self.discount_factor * max_next_q - current_q)
        self.q_table[state, action] = new_q
    
    def train(self, num_episodes):
        print(f"\n🧠 Entraînement Q-Learning sur {num_episodes} épisodes...")
        print(f"📊 Paramètres:")
        print(f"   - Learning Rate (α)    : {self.learning_rate}")
        print(f"   - Discount Factor (γ)  : {self.discount_factor}")
        print(f"   - Epsilon initial (ε)  : {self.epsilon}")
        print(f"   - Epsilon Decay        : {self.epsilon_decay}")
        print(f"   - Epsilon Min          : {self.epsilon_min}")
        
        steps_per_episode = []
        rewards_per_episode = []
        epsilon_history = []
        
        start_time = time.time()
        
        for episode in tqdm(range(num_episodes), desc="Entraînement"):
            state, _ = self.env.reset()
            total_reward = 0
            steps = 0
            done = False
            
            while not done and steps < self.max_steps_per_episode:
                action = self.choose_action(state, training=True)
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                
                self.update_q_table(state, action, reward, next_state)
                
                total_reward += reward
                state = next_state
                steps += 1
            
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
            
            steps_per_episode.append(steps)
            rewards_per_episode.append(total_reward)
            epsilon_history.append(self.epsilon)
        
        execution_time = time.time() - start_time
        
        return {
            'steps_per_episode': steps_per_episode,
            'rewards_per_episode': rewards_per_episode,
            'epsilon_history': epsilon_history,
            'avg_steps': np.mean(steps_per_episode),
            'avg_reward': np.mean(rewards_per_episode),
            'execution_time': execution_time,
            'final_epsilon': self.epsilon
        }
    
    def train_time_limited(self, time_budget_seconds, max_episodes=1_000_000):
        print(f"\n⏱️  Entraînement Q-Learning borné à {time_budget_seconds}s (paramètres optimisés)...")
        print(f"📊 Paramètres:")
        print(f"   - Learning Rate (α)    : {self.learning_rate}")
        print(f"   - Discount Factor (γ)  : {self.discount_factor}")
        print(f"   - Epsilon initial (ε)  : {self.epsilon}")
        print(f"   - Epsilon Decay        : {self.epsilon_decay}")

        steps_per_episode = []
        rewards_per_episode = []
        epsilon_history = []

        start_time = time.time()
        episode = 0

        with tqdm(total=round(time_budget_seconds, 2), desc="Entraînement", unit="s") as pbar:
            elapsed_shown = 0.0
            while True:
                elapsed = time.time() - start_time
                if elapsed >= time_budget_seconds or episode >= max_episodes:
                    break

                state, _ = self.env.reset()
                total_reward = 0
                steps = 0
                done = False

                while not done and steps < self.max_steps_per_episode:
                    action = self.choose_action(state, training=True)
                    next_state, reward, terminated, truncated, _ = self.env.step(action)
                    done = terminated or truncated

                    self.update_q_table(state, action, reward, next_state)

                    total_reward += reward
                    state = next_state
                    steps += 1

                self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

                steps_per_episode.append(steps)
                rewards_per_episode.append(total_reward)
                epsilon_history.append(self.epsilon)
                episode += 1

                new_elapsed = min(time.time() - start_time, time_budget_seconds)
                pbar.update(new_elapsed - elapsed_shown)
                elapsed_shown = new_elapsed

        execution_time = time.time() - start_time

        return {
            'steps_per_episode': steps_per_episode,
            'rewards_per_episode': rewards_per_episode,
            'epsilon_history': epsilon_history,
            'avg_steps': np.mean(steps_per_episode) if steps_per_episode else float('nan'),
            'avg_reward': np.mean(rewards_per_episode) if rewards_per_episode else float('nan'),
            'execution_time': execution_time,
            'final_epsilon': self.epsilon,
            'episodes_completed': episode
        }

    def test(self, num_episodes):
        print(f"\n🧪 Test Q-Learning sur {num_episodes} épisodes...")
        print(f"   Epsilon actuel: {self.epsilon:.4f} (mode exploitation)")
        
        steps_per_episode = []
        rewards_per_episode = []
        
        start_time = time.time()
        
        for episode in tqdm(range(num_episodes), desc="Test"):
            state, _ = self.env.reset()
            total_reward = 0
            steps = 0
            done = False
            
            while not done and steps < self.max_steps_per_episode:
                action = self.choose_action(state, training=False)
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
        print("\n🎬 Affichage d'un épisode Q-Learning...")
        env = gym.make('Taxi-v3', render_mode='human')
        state, _ = env.reset()
        done = False
        steps = 0
        total_reward = 0
        
        while not done and steps < self.max_steps_per_episode:
            action = np.argmax(self.q_table[state])
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
            steps += 1
            time.sleep(0.5)
        
        env.close()
        print(f"✅ Épisode terminé en {steps} étapes avec une récompense de {total_reward}")
    
    def save_model(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump({
                'q_table': self.q_table,
                'learning_rate': self.learning_rate,
                'discount_factor': self.discount_factor,
                'epsilon': self.epsilon
            }, f)
        print(f"✅ Modèle sauvegardé dans {filename}")
    
    def load_model(self, filename):
        with open(filename, 'rb') as f:
            data = pickle.load(f)
            self.q_table = data['q_table']
            self.learning_rate = data['learning_rate']
            self.discount_factor = data['discount_factor']
            self.epsilon = data['epsilon']
        print(f"✅ Modèle chargé depuis {filename}")
    
    def close(self):
        self.env.close()
