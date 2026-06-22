# Monte Carlo

## Principe

Monte Carlo est une méthode de contrôle **on-policy** qui apprend uniquement à partir d'épisodes complets : elle attend la fin de l'épisode pour connaître le retour réel `G` (somme actualisée des récompenses) et met alors à jour les valeurs Q de chaque paire état-action visitée. Contrairement aux méthodes TD (SARSA, Q-Learning), elle **ne bootstrap pas** : aucune estimation Q n'entre dans la cible de mise à jour.

## Comment il apprend

1. L'agent joue un épisode complet en ε-greedy et enregistre la trajectoire `(état, action, récompense)`.
2. En fin d'épisode, il calcule le retour actualisé `G_t = r_t + γ·r_{t+1} + γ²·r_{t+2} + …` pour chaque pas, par un parcours arrière.
3. Pour la **première visite** de chaque paire `(s, a)` dans l'épisode, il met à jour `Q(s,a) ← Q(s,a) + α·(G_t − Q(s,a))`.

Nous utilisons un **pas constant `α`** plutôt qu'une moyenne des retours : la politique ε-greedy s'améliore au fil de l'entraînement, donc les épisodes récents sont plus représentatifs que les premiers épisodes quasi aléatoires.

## Différence avec les méthodes TD

- **Cible sans biais, mais à forte variance** : `G` est le vrai retour observé (pas de biais de bootstrap), mais il accumule le hasard de tout le reste de l'épisode — en début d'entraînement sur Taxi, un épisode dure jusqu'à 200 pas quasi aléatoires, d'où des cibles très bruitées.
- **Apprentissage différé** : aucune mise à jour avant la fin de l'épisode, alors que TD apprend à chaque pas. Sur des épisodes longs, l'information se propage plus lentement.
- Conséquence attendue et observée : Monte Carlo **converge plus lentement** que SARSA/Q-Learning sur Taxi-v3, à budget d'épisodes égal.

## Quand utiliser Monte Carlo

- Environnements épisodiques où les épisodes se terminent de façon fiable
- Quand on veut des cibles non biaisées (pas de propagation d'erreurs d'estimation)
- Comme référence pédagogique : c'est le pont naturel entre l'agent aléatoire et les méthodes TD

## Performances sur Taxi-v3

Avec les hyperparamètres par défaut (α=0.1, γ=0.99, ε décroissant) et 10 000 épisodes, Monte Carlo atteint ~99,7 % de succès en évaluation exhaustive (299/300 états initiaux résolus), avec ~14,9 pas en moyenne — légèrement en retrait de Q-Learning (100 %, ~13 pas), illustrant le coût de la variance des cibles et de l'apprentissage différé.
