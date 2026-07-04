# Taxi Driver — Reinforcement Learning

Projet Taxi-v3 (Gymnasium) : un taxi doit apprendre à ramasser un passager et le déposer à la
bonne destination en un minimum d'étapes, par apprentissage par renforcement.

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Structure

```
IA-TaxiDriver/
├── main.py                     # point d'entrée, 3 modes (user / time_limited / benchmark)
├── quick_test.py                # test rapide (Brute Force + Q-Learning sur peu d'épisodes)
├── sweep_hyperparameters.py     # recherche d'hyperparamètres, génère report/sweep_results.json
├── algorithms/
│   ├── brute_force.py           # baseline aléatoire
│   ├── q_learning.py            # Q-Learning (off-policy)
│   └── sarsa.py                 # SARSA (on-policy), pour comparaison
├── config/
│   └── parameters.py            # jeux de paramètres par défaut / optimisés
├── benchmark/
│   └── benchmark.py             # comparaison des algos (tableaux, stats, JSON)
├── visualization/
│   ├── plotter.py                # graphiques (courbes, barres, distributions)
│   └── display.py                # affichage d'épisodes en direct (render_mode='human')
├── utils/
│   └── helpers.py                # fonctions d'affichage / statistiques communes
├── models/                       # Q-tables entraînées sauvegardées (.pkl)
└── report/
    ├── report.md                 # rapport complet avec résultats et analyse
    └── figures/                   # graphiques générés par les runs
```

## Utilisation

```bash
python main.py --mode user           # paramètres réglables à la main
python main.py --mode time_limited   # entraînement borné à un temps donné (paramètres optimisés)
python main.py --mode benchmark      # compare Brute Force / Q-Learning (défaut, optimisé) / SARSA
```

Dans les trois modes, le nombre d'épisodes d'entraînement et de test est demandé au lancement.

Pour reproduire la recherche d'hyperparamètres du rapport :

```bash
python sweep_hyperparameters.py
```

## Algorithmes

- **Brute Force** : actions aléatoires, sert de référence (~197 étapes en moyenne, l'agent ne
  livre presque jamais avant la troncature de l'environnement à 200 pas).
- **Q-Learning** : Q-table 500×6 mise à jour par la règle de Bellman, politique ε-greedy.
  Converge vers ~13 étapes en moyenne, proche de l'optimal théorique.
- **SARSA** : même structure que le Q-Learning, mise à jour on-policy. Ajouté pour comparer
  on-policy vs off-policy sur ce même environnement (voir `report/report.md` §7).

## Résultats

Le détail des benchmarks, la recherche d'hyperparamètres et l'analyse complète sont dans
[`report/report.md`](report/report.md). Les graphiques et fichiers JSON associés sont dans
`report/figures/` et `report/*.json`.
