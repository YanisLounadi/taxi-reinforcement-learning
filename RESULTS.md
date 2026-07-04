# Taxi Driver - Resultats de benchmark

Generation: 2026-07-04 15:17:39

Configuration commune: Taxi-v3, max_steps=200, seed=7, evaluation sur 100 episodes.
Les rewards de test utilisent la definition standard Taxi-v3. Le reward shaping est applique uniquement pendant l'entrainement.

| Run | Algo | Train episodes | Mean reward | Mean base reward | Mean steps | Success | Illegal actions |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| random_bruteforce | random | 0 | -787.14 | -787.14 | 198.27 | 3.0% | 65.50 |
| q_learning_first_try | q_learning | 1200 | -101.29 | -101.29 | 111.16 | 47.0% | 0.00 |
| q_learning_optimized | q_learning | 5000 | 8.00 | 8.00 | 13.00 | 100.0% | 0.00 |
| deep_q_learning | deep_q_learning | 4500 | 3.59 | 3.59 | 17.20 | 99.0% | 0.00 |
| sarsa_comparison | sarsa | 5000 | 7.52 | 7.52 | 13.48 | 100.0% | 0.00 |

## Lecture rapide

Le meilleur run de cette execution est `q_learning_optimized` avec 13.00 steps moyens, 8.00 de reward moyen standard et 100.0% de succes.

Le baseline `random_bruteforce` sert de point de comparaison naif: il explore les actions uniformement et n'apprend pas de politique.
`q_learning_first_try` represente le premier modele non optimise, sans reward shaping et avec une exploration plus simple.
`q_learning_optimized` augmente le discount factor, garde plus longtemps l'exploration utile, puis exploite une Q-table apprise avec shaping de distance.
`deep_q_learning` utilise un reseau MLP, un replay buffer et un target network pour approximer Q(s, a).
`sarsa_comparison` ajoute un comparatif on-policy.

## Strategie d'optimisation

- Epsilon-greedy avec decay progressif pour couvrir davantage d'etats au debut.
- Discount factor eleve pour favoriser la livraison finale a +20 malgre les couts par step.
- Reward shaping de distance pendant le training pour recompenser le rapprochement vers la cible courante.
- Evaluation separee du training et sans exploration pour comparer les politiques apprises sur le reward Taxi-v3 standard.
- Deep Q-Learning: encodage one-hot de l'etat Taxi-v3, couche cachee ReLU, replay buffer, batch learning et synchronisation periodique du target network.

## Reproduire

```bash
python3 scripts/generate_results.py
```

Pour changer le nombre d'episodes ou les hyperparametres, utilisez l'interface web locale ou modifiez les profils dans `taxi_driver/benchmark.py`.
