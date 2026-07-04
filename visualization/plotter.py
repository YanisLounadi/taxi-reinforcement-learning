import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sns.set_style("whitegrid")

def plot_training_progress(steps_history, rewards_history, title="Progression de l'entraînement", save_path=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    window_size = max(1, len(steps_history) // 100)
    steps_smooth = np.convolve(steps_history, np.ones(window_size)/window_size, mode='valid')
    rewards_smooth = np.convolve(rewards_history, np.ones(window_size)/window_size, mode='valid')
    
    ax1.plot(steps_history, alpha=0.3, label='Étapes brutes')
    ax1.plot(steps_smooth, linewidth=2, label=f'Moyenne mobile ({window_size} épisodes)')
    ax1.set_xlabel('Épisode')
    ax1.set_ylabel('Nombre d\'étapes')
    ax1.set_title('Évolution du nombre d\'étapes')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(rewards_history, alpha=0.3, label='Récompenses brutes')
    ax2.plot(rewards_smooth, linewidth=2, label=f'Moyenne mobile ({window_size} épisodes)')
    ax2.set_xlabel('Épisode')
    ax2.set_ylabel('Récompense totale')
    ax2.set_title('Évolution des récompenses')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Graphique sauvegardé: {save_path}")
    
    plt.show()

def plot_epsilon_decay(epsilon_history, save_path=None):
    plt.figure(figsize=(10, 5))
    plt.plot(epsilon_history, linewidth=2)
    plt.xlabel('Épisode')
    plt.ylabel('Epsilon (ε)')
    plt.title('Décroissance de l\'exploration (Epsilon)')
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Graphique sauvegardé: {save_path}")
    
    plt.show()

def plot_comparison(results_dict, metric='avg_steps', save_path=None):
    algorithms = list(results_dict.keys())
    values = [results_dict[algo][metric] for algo in algorithms]

    palette = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
    colors = [palette[i % len(palette)] for i in range(len(algorithms))]

    plt.figure(figsize=(10, 6))
    bars = plt.bar(algorithms, values, color=colors)
    
    plt.xlabel('Algorithme', fontsize=12)
    ylabel = 'Nombre moyen d\'étapes' if metric == 'avg_steps' else 'Récompense moyenne'
    plt.ylabel(ylabel, fontsize=12)
    plt.title(f'Comparaison des algorithmes - {ylabel}', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Graphique sauvegardé: {save_path}")
    
    plt.show()

def plot_distribution(steps_list, algorithm_name, save_path=None):
    plt.figure(figsize=(10, 6))
    plt.hist(steps_list, bins=30, color='#4ECDC4', edgecolor='black', alpha=0.7)
    plt.axvline(np.mean(steps_list), color='red', linestyle='--', linewidth=2, label=f'Moyenne: {np.mean(steps_list):.2f}')
    plt.xlabel('Nombre d\'étapes')
    plt.ylabel('Fréquence')
    plt.title(f'Distribution du nombre d\'étapes - {algorithm_name}', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Graphique sauvegardé: {save_path}")
    
    plt.show()

def plot_multiple_training_curves(results_list, labels, save_path=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
    
    for i, (results, label) in enumerate(zip(results_list, labels)):
        steps = results['steps_per_episode']
        rewards = results['rewards_per_episode']
        
        window_size = max(1, len(steps) // 100)
        steps_smooth = np.convolve(steps, np.ones(window_size)/window_size, mode='valid')
        rewards_smooth = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
        
        ax1.plot(steps_smooth, linewidth=2, label=label, color=colors[i % len(colors)])
        ax2.plot(rewards_smooth, linewidth=2, label=label, color=colors[i % len(colors)])
    
    ax1.set_xlabel('Épisode')
    ax1.set_ylabel('Nombre d\'étapes (moyenne mobile)')
    ax1.set_title('Comparaison de l\'évolution des étapes')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.set_xlabel('Épisode')
    ax2.set_ylabel('Récompense (moyenne mobile)')
    ax2.set_title('Comparaison de l\'évolution des récompenses')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle('Comparaison des courbes d\'apprentissage', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Graphique sauvegardé: {save_path}")
    
    plt.show()
