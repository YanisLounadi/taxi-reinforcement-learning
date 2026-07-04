import numpy as np
import pandas as pd
from tabulate import tabulate
import json
import os

class Benchmark:
    def __init__(self):
        self.results = {}
    
    def add_result(self, algorithm_name, result_data):
        self.results[algorithm_name] = result_data
        print(f"✅ Résultats ajoutés pour: {algorithm_name}")
    
    def compare_algorithms(self):
        if not self.results:
            print("❌ Aucun résultat à comparer")
            return
        
        print("\n" + "="*80)
        print("  COMPARAISON DES ALGORITHMES")
        print("="*80)
        
        comparison_data = []
        for algo_name, data in self.results.items():
            comparison_data.append({
                'Algorithme': algo_name,
                'Étapes moyennes': f"{data['avg_steps']:.2f}",
                'Récompense moyenne': f"{data['avg_reward']:.2f}",
                'Temps (s)': f"{data['execution_time']:.2f}",
                'Épisodes': len(data['steps_per_episode'])
            })
        
        df = pd.DataFrame(comparison_data)
        print(tabulate(df, headers='keys', tablefmt='grid', showindex=False))
        print("="*80 + "\n")
        
        return df
    
    def detailed_statistics(self):
        if not self.results:
            print("❌ Aucun résultat à analyser")
            return
        
        print("\n" + "="*80)
        print("  STATISTIQUES DÉTAILLÉES")
        print("="*80)
        
        for algo_name, data in self.results.items():
            steps = data['steps_per_episode']
            rewards = data['rewards_per_episode']
            
            print(f"\n📊 {algo_name}")
            print("-" * 80)
            print(f"  Étapes:")
            print(f"    - Moyenne    : {np.mean(steps):.2f}")
            print(f"    - Médiane    : {np.median(steps):.2f}")
            print(f"    - Écart-type : {np.std(steps):.2f}")
            print(f"    - Min        : {np.min(steps)}")
            print(f"    - Max        : {np.max(steps)}")
            print(f"\n  Récompenses:")
            print(f"    - Moyenne    : {np.mean(rewards):.2f}")
            print(f"    - Médiane    : {np.median(rewards):.2f}")
            print(f"    - Écart-type : {np.std(rewards):.2f}")
            print(f"    - Min        : {np.min(rewards):.2f}")
            print(f"    - Max        : {np.max(rewards):.2f}")
            print(f"\n  Performance:")
            print(f"    - Temps total       : {data['execution_time']:.2f}s")
            print(f"    - Temps par épisode : {data['execution_time']/len(steps):.4f}s")
        
        print("\n" + "="*80 + "\n")
    
    def calculate_improvement(self, baseline_algo, optimized_algo):
        if baseline_algo not in self.results or optimized_algo not in self.results:
            print("❌ Algorithmes non trouvés")
            return
        
        baseline_steps = self.results[baseline_algo]['avg_steps']
        optimized_steps = self.results[optimized_algo]['avg_steps']
        
        improvement_percent = ((baseline_steps - optimized_steps) / baseline_steps) * 100
        speedup = baseline_steps / optimized_steps
        
        print("\n" + "="*80)
        print("  AMÉLIORATION DES PERFORMANCES")
        print("="*80)
        print(f"\n  Baseline ({baseline_algo}):")
        print(f"    - Étapes moyennes: {baseline_steps:.2f}")
        print(f"\n  Optimisé ({optimized_algo}):")
        print(f"    - Étapes moyennes: {optimized_steps:.2f}")
        print(f"\n  📈 Amélioration:")
        print(f"    - Réduction: {improvement_percent:.2f}%")
        print(f"    - Speedup: {speedup:.2f}x plus rapide")
        print("="*80 + "\n")
        
        return {
            'improvement_percent': improvement_percent,
            'speedup': speedup
        }
    
    def save_results(self, filename='benchmark_results.json'):
        filepath = os.path.join('report', filename)
        os.makedirs('report', exist_ok=True)
        
        serializable_results = {}
        for algo_name, data in self.results.items():
            serializable_results[algo_name] = {
                'avg_steps': float(data['avg_steps']),
                'avg_reward': float(data['avg_reward']),
                'execution_time': float(data['execution_time']),
                'num_episodes': len(data['steps_per_episode']),
                'steps_stats': {
                    'mean': float(np.mean(data['steps_per_episode'])),
                    'std': float(np.std(data['steps_per_episode'])),
                    'min': int(np.min(data['steps_per_episode'])),
                    'max': int(np.max(data['steps_per_episode']))
                },
                'rewards_stats': {
                    'mean': float(np.mean(data['rewards_per_episode'])),
                    'std': float(np.std(data['rewards_per_episode'])),
                    'min': float(np.min(data['rewards_per_episode'])),
                    'max': float(np.max(data['rewards_per_episode']))
                }
            }
        
        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=4)
        
        print(f"✅ Résultats sauvegardés dans: {filepath}")
    
    def generate_report_table(self):
        if not self.results:
            return "Aucun résultat disponible"
        
        comparison_data = []
        for algo_name, data in self.results.items():
            steps = data['steps_per_episode']
            rewards = data['rewards_per_episode']
            
            comparison_data.append({
                'Algorithme': algo_name,
                'Étapes (moy)': f"{np.mean(steps):.2f}",
                'Étapes (std)': f"{np.std(steps):.2f}",
                'Récompense (moy)': f"{np.mean(rewards):.2f}",
                'Récompense (std)': f"{np.std(rewards):.2f}",
                'Temps (s)': f"{data['execution_time']:.2f}"
            })
        
        df = pd.DataFrame(comparison_data)
        return tabulate(df, headers='keys', tablefmt='github', showindex=False)
