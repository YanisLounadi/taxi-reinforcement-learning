# 2. Cinq algorithmes, un fil narratif

Chaque algorithme répond à une limite du précédent. Tous partagent la même infrastructure (boucle ε-greedy, métriques, sérialisation) : les différences mesurées viennent de l'algorithme, pas du harnais.

## 2.1. Random (baseline)

Actions uniformes. Sert de plancher de référence et valide le protocole.

## 2.2. Monte Carlo (on-policy, first-visit)

Premier algorithme *apprenant* : il joue un épisode complet, calcule le retour réel actualisé `G_t` de chaque pas, puis met à jour `Q(s,a) ← Q(s,a) + α(G_t − Q(s,a))` pour la première visite de chaque paire. Cibles **sans biais** (aucun bootstrap) mais à **forte variance** : `G` accumule le hasard de tout le reste de l'épisode — en début d'entraînement, 200 pas quasi aléatoires. Nous utilisons un pas constant α plutôt qu'une moyenne des retours, car la politique s'améliore en cours d'entraînement : les épisodes récents sont plus représentatifs.

## 2.3. SARSA (on-policy TD)

Réponse à la variance de Monte Carlo : apprendre **à chaque pas** en bootstrappant sur l'estimation suivante — `Q(s,a) ← Q(s,a) + α[r + γ·Q(s',a') − Q(s,a)]`, où `a'` est l'action réellement choisie (exploration comprise).

## 2.4. Q-Learning (off-policy TD)

Même règle, mais la cible utilise la **meilleure** action suivante (`max Q(s',·)`) : on apprend la politique optimale indépendamment de la politique d'exploration. SARSA et Q-Learning partagent exactement les mêmes hyperparamètres — toute différence mesurée est attribuable à on-policy vs off-policy, pas au tuning.

## 2.5. Deep Q-Network (DQN)

Remplace la Q-table par un réseau : que se passe-t-il quand on *approxime* au lieu de tabuler ? Architecture réelle du code :

```
état discret → nn.Embedding(500, 64) → ReLU → Linear(64, 64) → ReLU → Linear(64, 6)
```

L'état n'est **pas** encodé en one-hot : une couche `Embedding` apprend directement un vecteur de dimension 64 par état (équivalent fonctionnel d'une couche linéaire sur one-hot, sans matérialiser le vecteur creux). S'y ajoutent un replay buffer (10 000 transitions), un target network synchronisé tous les 100 épisodes, Adam (lr 0,001), batch 64, une optimisation tous les 4 pas et un gradient clipping à 1,0.
