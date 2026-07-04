import numpy as np
import time

def print_section(title):
    print("\n" + "="*60)
    print(f"  {title}")
    print("="*60)

def print_results(algorithm_name, episodes, avg_steps, avg_reward, execution_time):
    print(f"\n{'='*60}")
    print(f"  RÉSULTATS - {algorithm_name}")
    print(f"{'='*60}")
    print(f"  Nombre d'épisodes       : {episodes}")
    print(f"  Étapes moyennes         : {avg_steps:.2f}")
    print(f"  Récompense moyenne      : {avg_reward:.2f}")
    print(f"  Temps d'exécution       : {execution_time:.2f}s")
    print(f"{'='*60}\n")

def calculate_statistics(steps_list, rewards_list):
    return {
        'mean_steps': np.mean(steps_list),
        'std_steps': np.std(steps_list),
        'min_steps': np.min(steps_list),
        'max_steps': np.max(steps_list),
        'mean_reward': np.mean(rewards_list),
        'std_reward': np.std(rewards_list),
        'min_reward': np.min(rewards_list),
        'max_reward': np.max(rewards_list)
    }

def save_results(filename, results):
    import json
    with open(filename, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"✅ Résultats sauvegardés dans {filename}")

def load_results(filename):
    import json
    with open(filename, 'r') as f:
        return json.load(f)
