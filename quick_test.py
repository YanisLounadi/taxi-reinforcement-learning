import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from algorithms.brute_force import BruteForceAgent
from algorithms.q_learning import QLearningAgent
from config.parameters import Q_LEARNING_OPTIMIZED_PARAMS

def quick_test():
    print("\n" + "="*60)
    print("  🚕 TEST RAPIDE - TAXI DRIVER")
    print("="*60)
    
    print("\n📝 Ce test rapide va :")
    print("   1. Tester Brute Force sur 10 épisodes")
    print("   2. Entraîner Q-Learning sur 1000 épisodes")
    print("   3. Tester Q-Learning sur 10 épisodes")
    print("   4. Comparer les résultats")
    print("\n⏱️  Durée estimée : 1-2 minutes\n")
    
    input("Appuie sur ENTER pour commencer...")
    
    print("\n" + "="*60)
    print("  TEST 1/3 - BRUTE FORCE")
    print("="*60)
    bf_agent = BruteForceAgent()
    bf_results = bf_agent.test(10)
    print(f"\n✅ Brute Force - Étapes moyennes : {bf_results['avg_steps']:.2f}")
    bf_agent.close()
    
    print("\n" + "="*60)
    print("  TEST 2/3 - Q-LEARNING ENTRAÎNEMENT")
    print("="*60)
    q_agent = QLearningAgent(**Q_LEARNING_OPTIMIZED_PARAMS)
    q_train = q_agent.train(1000)
    print(f"\n✅ Entraînement terminé - Epsilon final : {q_train['final_epsilon']:.4f}")
    
    print("\n" + "="*60)
    print("  TEST 3/3 - Q-LEARNING TEST")
    print("="*60)
    q_results = q_agent.test(10)
    print(f"\n✅ Q-Learning - Étapes moyennes : {q_results['avg_steps']:.2f}")
    
    print("\n" + "="*60)
    print("  📊 RÉSULTATS COMPARATIFS")
    print("="*60)
    print(f"\n  Brute Force    : {bf_results['avg_steps']:.2f} étapes")
    print(f"  Q-Learning     : {q_results['avg_steps']:.2f} étapes")
    
    improvement = ((bf_results['avg_steps'] - q_results['avg_steps']) / bf_results['avg_steps']) * 100
    print(f"\n  🎯 Amélioration : {improvement:.1f}%")
    
    if improvement > 50:
        print("\n  ✅ SUCCÈS ! L'agent a bien appris !")
    elif improvement > 0:
        print("\n  ⚠️  L'agent a appris mais peut être amélioré")
        print("     Conseil : Augmente le nombre d'épisodes d'entraînement")
    else:
        print("\n  ❌ Problème d'apprentissage détecté")
    
    print("\n" + "="*60)
    print("\n💡 Pour un test complet, lance :")
    print("   python main.py --mode benchmark")
    print("\n" + "="*60 + "\n")
    
    q_agent.close()

if __name__ == "__main__":
    quick_test()
