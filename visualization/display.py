import gymnasium as gym
import time

def display_random_episodes(agent, num_episodes=3, delay=0.5):
    print(f"\n🎬 Affichage de {num_episodes} épisodes aléatoires...")
    
    env = gym.make('Taxi-v3', render_mode='human')
    
    for episode in range(num_episodes):
        print(f"\n--- Épisode {episode + 1}/{num_episodes} ---")
        state, _ = env.reset()
        done = False
        steps = 0
        total_reward = 0
        
        while not done and steps < 500:
            if hasattr(agent, 'q_table'):
                action = agent.choose_action(state, training=False)
            else:
                action = agent.choose_action(state)
            
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
            steps += 1
            time.sleep(delay)
        
        print(f"✅ Épisode {episode + 1} terminé:")
        print(f"   - Étapes: {steps}")
        print(f"   - Récompense: {total_reward}")
    
    env.close()
    print("\n✅ Affichage terminé")

def print_episode_details(state, action, reward, next_state, steps):
    action_names = ['Sud ⬇️', 'Nord ⬆️', 'Est ➡️', 'Ouest ⬅️', 'Pickup 🚖', 'Dropoff 🏁']
    print(f"Étape {steps}: Action = {action_names[action]}, Récompense = {reward}")
