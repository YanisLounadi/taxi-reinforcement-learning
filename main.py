import argparse
import os
from algorithms.brute_force import BruteForceAgent
from algorithms.q_learning import QLearningAgent
from algorithms.sarsa import SarsaAgent
from config.parameters import *
from benchmark.benchmark import Benchmark
from visualization.plotter import *
from visualization.display import display_random_episodes
from utils.helpers import print_section, print_results

def get_user_input(prompt, input_type=int, default=None):
    while True:
        try:
            user_input = input(f"{prompt} [{default}]: ").strip()
            if user_input == "" and default is not None:
                return default
            return input_type(user_input)
        except ValueError:
            print(f"❌ Entrée invalide. Veuillez entrer un {input_type.__name__}")

def ask_yes_no(prompt):
    return input(f"{prompt} (o/n) : ").strip().lower() == 'o'

def mode_user():
    print_section("MODE USER - Configuration Personnalisée")

    print("\n📋 Configuration de l'entraînement:")
    train_episodes = get_user_input("Nombre d'épisodes d'entraînement", int, 10000)
    test_episodes = get_user_input("Nombre d'épisodes de test", int, 100)

    print("\n⚙️  Configuration des paramètres Q-Learning:")
    learning_rate = get_user_input("Learning Rate (α)", float, 0.7)
    discount_factor = get_user_input("Discount Factor (γ)", float, 0.95)
    epsilon = get_user_input("Epsilon initial (ε)", float, 1.0)
    epsilon_decay = get_user_input("Epsilon Decay", float, 0.9995)
    epsilon_min = get_user_input("Epsilon Min", float, 0.01)

    compare_brute = ask_yes_no("\n🤔 Voulez-vous comparer avec Brute Force ?")

    benchmark = Benchmark()

    if compare_brute:
        print_section("BRUTE FORCE - Baseline")
        bf_agent = BruteForceAgent()
        bf_test_results = bf_agent.test(test_episodes)

        print_results("Brute Force (Test)", test_episodes,
                     bf_test_results['avg_steps'],
                     bf_test_results['avg_reward'],
                     bf_test_results['execution_time'])

        benchmark.add_result("Brute Force", bf_test_results)
        bf_agent.close()

    print_section("Q-LEARNING - Entraînement")
    q_agent = QLearningAgent(
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        epsilon_min=epsilon_min
    )

    q_train_results = q_agent.train(train_episodes)

    print_results("Q-Learning (Entraînement)", train_episodes,
                 q_train_results['avg_steps'],
                 q_train_results['avg_reward'],
                 q_train_results['execution_time'])

    print_section("Q-LEARNING - Test")
    q_test_results = q_agent.test(test_episodes)

    print_results("Q-Learning (Test)", test_episodes,
                 q_test_results['avg_steps'],
                 q_test_results['avg_reward'],
                 q_test_results['execution_time'])

    benchmark.add_result("Q-Learning", q_test_results)

    print("\n📊 Génération des graphiques...")
    plot_training_progress(
        q_train_results['steps_per_episode'],
        q_train_results['rewards_per_episode'],
        title="Q-Learning - Progression de l'entraînement",
        save_path="report/figures/user_mode_training.png"
    )

    if 'epsilon_history' in q_train_results:
        plot_epsilon_decay(
            q_train_results['epsilon_history'],
            save_path="report/figures/user_mode_epsilon_decay.png"
        )

    benchmark.compare_algorithms()
    benchmark.detailed_statistics()

    if compare_brute:
        benchmark.calculate_improvement("Brute Force", "Q-Learning")

    benchmark.save_results('user_mode_results.json')

    if ask_yes_no("\n🎬 Voulez-vous afficher des épisodes ?"):
        num_display = get_user_input("Combien d'épisodes ?", int, 3)
        display_random_episodes(q_agent, num_display)

    if ask_yes_no("\n💾 Voulez-vous sauvegarder le modèle ?"):
        q_agent.save_model('models/q_learning_user.pkl')

    q_agent.close()
    print("\n✅ Mode User terminé !")

def mode_time_limited():
    print_section("MODE TIME-LIMITED - Budget de temps donné")

    print("\n📋 Configuration:")
    print("   Ce mode entraîne l'agent avec des paramètres déjà optimisés,")
    print("   mais s'arrête dès que le budget de temps est écoulé (pas un nombre d'épisodes fixe).")
    time_budget = get_user_input("Budget de temps pour l'entraînement (en secondes)", float, 15.0)
    test_episodes = get_user_input("Nombre d'épisodes de test", int, 100)

    benchmark = Benchmark()

    print_section("BRUTE FORCE - Référence (aucun apprentissage)")
    bf_agent = BruteForceAgent(**BRUTE_FORCE_PARAMS)
    bf_test_results = bf_agent.test(test_episodes)
    print_results("Brute Force", test_episodes,
                 bf_test_results['avg_steps'],
                 bf_test_results['avg_reward'],
                 bf_test_results['execution_time'])
    benchmark.add_result("Brute Force", bf_test_results)
    bf_agent.close()

    print_section(f"Q-LEARNING - Entraînement limité à {time_budget}s")
    q_agent = QLearningAgent(**Q_LEARNING_OPTIMIZED_PARAMS)
    train_results = q_agent.train_time_limited(time_budget)

    print(f"\n⏱️  Épisodes joués dans le temps imparti : {train_results['episodes_completed']}")
    print(f"⏱️  Epsilon en fin d'entraînement          : {train_results['final_epsilon']:.4f}")

    test_results = q_agent.test(test_episodes)
    print_results(f"Q-Learning (budget {time_budget}s)", test_episodes,
                 test_results['avg_steps'],
                 test_results['avg_reward'],
                 test_results['execution_time'])

    benchmark.add_result(f"Q-Learning ({time_budget}s)", test_results)

    print("\n📊 Génération des graphiques...")
    plot_training_progress(
        train_results['steps_per_episode'],
        train_results['rewards_per_episode'],
        title=f"Q-Learning - Entraînement borné à {time_budget}s ({train_results['episodes_completed']} épisodes)",
        save_path="report/figures/time_limited_training.png"
    )
    plot_epsilon_decay(
        train_results['epsilon_history'],
        save_path="report/figures/time_limited_epsilon_decay.png"
    )

    benchmark.compare_algorithms()
    benchmark.calculate_improvement("Brute Force", f"Q-Learning ({time_budget}s)")
    benchmark.save_results('time_limited_mode_results.json')

    if ask_yes_no("\n🎬 Voulez-vous afficher des épisodes ?"):
        num_display = get_user_input("Combien d'épisodes ?", int, 3)
        display_random_episodes(q_agent, num_display)

    if ask_yes_no("\n💾 Voulez-vous sauvegarder le modèle ?"):
        q_agent.save_model('models/q_learning_time_limited.pkl')

    q_agent.close()
    print("\n✅ Mode Time-Limited terminé !")

def mode_benchmark():
    print_section("MODE BENCHMARK - Comparaison Complète")

    train_episodes = get_user_input("Nombre d'épisodes d'entraînement", int, 10000)
    test_episodes = get_user_input("Nombre d'épisodes de test", int, 100)

    benchmark = Benchmark()

    print_section("1/5 - BRUTE FORCE (baseline aléatoire)")
    bf_agent = BruteForceAgent(**BRUTE_FORCE_PARAMS)
    bf_results = bf_agent.test(test_episodes)
    benchmark.add_result("Brute Force", bf_results)
    bf_agent.close()

    print_section("2/5 - Q-LEARNING (paramètres par défaut)")
    q_default = QLearningAgent(**Q_LEARNING_DEFAULT_PARAMS)
    q_default_train = q_default.train(train_episodes)
    q_default_results = q_default.test(test_episodes)
    benchmark.add_result("Q-Learning (Default)", q_default_results)

    print_section("3/5 - Q-LEARNING (paramètres optimisés)")
    q_opt = QLearningAgent(**Q_LEARNING_OPTIMIZED_PARAMS)
    q_opt_train = q_opt.train(train_episodes)
    q_opt_results = q_opt.test(test_episodes)
    benchmark.add_result("Q-Learning (Optimized)", q_opt_results)

    print_section("4/5 - SARSA (on-policy, mêmes paramètres optimisés)")
    sarsa_agent = SarsaAgent(**Q_LEARNING_OPTIMIZED_PARAMS)
    sarsa_train = sarsa_agent.train(train_episodes)
    sarsa_results = sarsa_agent.test(test_episodes)
    benchmark.add_result("SARSA", sarsa_results)

    print_section("5/5 - Résultats")
    benchmark.compare_algorithms()
    benchmark.detailed_statistics()
    benchmark.calculate_improvement("Brute Force", "Q-Learning (Optimized)")
    benchmark.calculate_improvement("Q-Learning (Default)", "Q-Learning (Optimized)")
    benchmark.calculate_improvement("Q-Learning (Optimized)", "SARSA")
    benchmark.save_results('full_benchmark_results.json')

    print("\n📊 Génération des graphiques de comparaison...")

    plot_multiple_training_curves(
        [q_default_train, q_opt_train, sarsa_train],
        ["Q-Learning Default", "Q-Learning Optimized", "SARSA"],
        save_path="report/figures/comparison_training.png"
    )

    comparison_results = {
        "Brute Force": bf_results,
        "Q-Learning Default": q_default_results,
        "Q-Learning Optimized": q_opt_results,
        "SARSA": sarsa_results
    }

    plot_comparison(comparison_results, metric='avg_steps',
                    save_path="report/figures/comparison_steps.png")
    plot_comparison(comparison_results, metric='avg_reward',
                    save_path="report/figures/comparison_rewards.png")

    if ask_yes_no("\n🎬 Voulez-vous afficher des épisodes avec le meilleur agent (Q-Learning optimisé) ?"):
        display_random_episodes(q_opt, 3)

    if ask_yes_no("\n💾 Voulez-vous sauvegarder les modèles entraînés ?"):
        q_opt.save_model('models/q_learning_optimized.pkl')
        sarsa_agent.save_model('models/sarsa.pkl')

    q_default.close()
    q_opt.close()
    sarsa_agent.close()

    print("\n✅ Benchmark complet terminé !")

def main():
    parser = argparse.ArgumentParser(description='Taxi Driver - Reinforcement Learning Project')
    parser.add_argument('--mode', type=str, choices=['user', 'time_limited', 'benchmark'],
                       default='user', help='Mode d\'exécution')

    args = parser.parse_args()

    print("\n" + "="*60)
    print("  TAXI DRIVER - REINFORCEMENT LEARNING")
    print("="*60)

    os.makedirs('report/figures', exist_ok=True)
    os.makedirs('models', exist_ok=True)

    if args.mode == 'user':
        mode_user()
    elif args.mode == 'time_limited':
        mode_time_limited()
    elif args.mode == 'benchmark':
        mode_benchmark()

if __name__ == "__main__":
    main()
