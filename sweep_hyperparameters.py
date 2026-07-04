"""
Petit outil de recherche d'hyperparamètres pour le Q-Learning.

Le sujet demande de justifier les choix de paramètres avec des mesures, pas
seulement à l'intuition. Ce script entraîne un agent frais pour chaque valeur
testée (les autres paramètres restant fixés à la config par défaut) et
enregistre : performance finale au test, vitesse de convergence à
l'entraînement, temps de calcul.

Usage : python sweep_hyperparameters.py
Résultats : report/sweep_results.json + report/figures/sweep_*.png
"""
import contextlib
import io
import json
import os
import time

import numpy as np

from algorithms.q_learning import QLearningAgent
from visualization.plotter import plt

TRAIN_EPISODES = 8000
TEST_EPISODES = 200

BASE_PARAMS = {
    'learning_rate': 0.7,
    'discount_factor': 0.95,
    'epsilon': 1.0,
    'epsilon_decay': 0.9995,
    'epsilon_min': 0.01,
}

SWEEPS = {
    'learning_rate': [0.1, 0.3, 0.5, 0.7, 0.9],
    'discount_factor': [0.8, 0.9, 0.95, 0.99],
    'epsilon_decay': [0.99, 0.995, 0.9995, 0.9999],
}


def episodes_to_convergence(rewards, window=200, threshold=0.95):
    """Renvoie l'épisode approximatif où la moyenne glissante atteint
    threshold * niveau final. Sert à comparer la vitesse d'apprentissage,
    pas juste la performance finale."""
    rewards = np.array(rewards, dtype=float)
    if len(rewards) < window * 2:
        return None

    final_level = np.mean(rewards[-window:])
    if final_level <= 0:
        return None

    rolling = np.convolve(rewards, np.ones(window) / window, mode='valid')
    target = threshold * final_level
    reached = np.where(rolling >= target)[0]
    return int(reached[0]) if len(reached) else None


def run_one_config(params):
    agent = QLearningAgent(**params, max_steps_per_episode=500)
    with contextlib.redirect_stdout(io.StringIO()):
        train_results = agent.train(TRAIN_EPISODES)
        test_results = agent.test(TEST_EPISODES)
    agent.close()

    return {
        **{k: params[k] for k in ('learning_rate', 'discount_factor', 'epsilon_decay')},
        'avg_steps_test': float(test_results['avg_steps']),
        'avg_reward_test': float(test_results['avg_reward']),
        'train_time_s': float(train_results['execution_time']),
        'final_epsilon': float(train_results['final_epsilon']),
        'episodes_to_95pct_convergence': episodes_to_convergence(train_results['rewards_per_episode']),
    }


def run_sweep_for_param(param_name, values):
    print(f"\n=== Sweep sur '{param_name}' : {values} ===")
    results = []
    for value in values:
        params = dict(BASE_PARAMS)
        params[param_name] = value
        t0 = time.time()
        result = run_one_config(params)
        results.append(result)
        print(f"  {param_name}={value:<8} -> "
              f"steps={result['avg_steps_test']:.2f}  "
              f"reward={result['avg_reward_test']:.2f}  "
              f"convergence@ep={result['episodes_to_95pct_convergence']}  "
              f"({time.time() - t0:.1f}s)")
    return results


def plot_sweep(param_name, results, save_path):
    values = [r[param_name] for r in results]
    steps = [r['avg_steps_test'] for r in results]
    convergence = [r['episodes_to_95pct_convergence'] or TRAIN_EPISODES for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot([str(v) for v in values], steps, marker='o', linewidth=2, color='#4ECDC4')
    ax1.set_xlabel(param_name)
    ax1.set_ylabel("Étapes moyennes (test)")
    ax1.set_title("Performance finale")
    ax1.grid(True, alpha=0.3)

    ax2.plot([str(v) for v in values], convergence, marker='o', linewidth=2, color='#FF6B6B')
    ax2.set_xlabel(param_name)
    ax2.set_ylabel("Épisode où 95% du niveau final est atteint")
    ax2.set_title("Vitesse de convergence")
    ax2.grid(True, alpha=0.3)

    plt.suptitle(f"Sweep — {param_name}", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  Graphique sauvegardé : {save_path}")


def main():
    os.makedirs('report/figures', exist_ok=True)

    all_results = {}
    for param_name, values in SWEEPS.items():
        results = run_sweep_for_param(param_name, values)
        all_results[param_name] = results
        plot_sweep(param_name, results, f"report/figures/sweep_{param_name}.png")

    with open('report/sweep_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    print("\nRésultats complets sauvegardés dans report/sweep_results.json")


if __name__ == "__main__":
    main()
