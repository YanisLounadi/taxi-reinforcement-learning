# Rapport : Apprentissage par Renforcement sur Taxi-v3

## 1. Environnement

**Taxi-v3** est un environnement de la librairie Gymnasium (ex-OpenAI Gym). Un taxi doit naviguer dans une grille 5x5 pour prendre un passager a un emplacement et le deposer a une destination.

| Propriete           | Valeur                                    |
|---------------------|-------------------------------------------|
| Espace d'etats      | 500 (5x5 positions x 5 lieux passager x 4 destinations) |
| Espace d'actions    | 6 (sud, nord, est, ouest, prendre, deposer) |
| Recompense reussite | +20                                       |
| Penalite par pas    | -1                                        |
| Penalite illegale   | -10 (prise/depot au mauvais endroit)      |
| Deterministe        | Oui                                       |
| Max steps           | 200 (troncature)                          |

## 2. Algorithmes implementes

### 2.1 Random (baseline)

Agent aleatoire servant de reference. Choisit une action uniformement au hasard a chaque pas.

**Parametres** : aucun.

### 2.2 SARSA (on-policy TD control)

Methode tabulaire qui met a jour la Q-table en utilisant l'action **reellement prise** dans l'etat suivant.

**Regle de mise a jour** :

```
Q(s, a) <- Q(s, a) + alpha * [r + gamma * Q(s', a') - Q(s, a)]
```

ou `a'` est l'action choisie par la politique epsilon-greedy dans `s'`.

**Parametres** :

| Parametre      | Valeur | Justification                                      |
|----------------|--------|----------------------------------------------------|
| alpha           | 0.1    | Taux d'apprentissage modere, bon compromis stabilite/vitesse |
| gamma           | 0.99   | Forte valorisation des recompenses futures (le depot final vaut +20) |
| epsilon initial | 1.0    | Exploration complete au debut                      |
| epsilon min     | 0.01   | Exploration residuelle pour eviter les minima locaux |
| epsilon decay   | 0.9995 | Decroissance multiplicative par episode, atteint ~0.01 vers l'episode 7000 |

**Structure** : Q-table de dimension 500 x 6 (initialisee a zero).

### 2.3 Q-Learning (off-policy TD control)

Methode tabulaire qui met a jour la Q-table en utilisant l'action **optimale** dans l'etat suivant, independamment de l'action reellement prise.

**Regle de mise a jour** :

```
Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]
```

**Parametres** : identiques a SARSA (voir section 2.2).

La seule difference entre SARSA et Q-Learning est la regle de mise a jour. Utiliser les memes hyperparametres permet une comparaison equitable : toute difference de performance est attribuable a la methode (on-policy vs off-policy), pas au tuning.

### 2.4 Deep Q-Network (DQN)

Remplace la Q-table par un reseau de neurones feedforward. Utilise un replay buffer et un target network pour stabiliser l'apprentissage.

**Architecture du reseau** :

```
Input (500, one-hot) -> Linear(64) -> ReLU -> Linear(64) -> ReLU -> Linear(6)
```

**Parametres** :

| Parametre           | Valeur | Justification                                      |
|---------------------|--------|----------------------------------------------------|
| lr (learning rate)  | 0.001  | Valeur standard pour Adam sur petits reseaux       |
| gamma               | 0.99   | Identique aux methodes tabulaires pour comparaison |
| epsilon initial     | 1.0    | Exploration complete au debut                      |
| epsilon min         | 0.01   | Exploration residuelle                             |
| epsilon decay       | 0.9995 | Meme strategie de decay que les methodes tabulaires |
| batch size          | 64     | Taille standard pour mini-batch SGD                |
| replay buffer size  | 10 000 | Suffisant pour Taxi-v3 (episodes courts)           |
| target update freq  | 100    | Synchronisation du target network tous les 100 episodes |
| hidden sizes        | [64, 64] | 2 couches cachees, suffisant pour 500 etats       |
| optimize freq       | 4      | Optimisation toutes les 4 steps (ratio standard)   |
| max grad norm       | 1.0    | Gradient clipping pour stabilite                   |
| optimizer           | Adam   | Optimiseur adaptatif standard                      |
| loss                | MSE    | Mean Squared Error sur les TD targets              |

**Encodage d'etat** : one-hot de dimension 500 (chaque etat discret est converti en vecteur binaire).

## 3. Protocole de benchmark

| Parametre         | Valeur                         |
|-------------------|--------------------------------|
| Episodes d'entrainement | 10 000 par run            |
| Episodes de test  | 100 par run                    |
| Seeds             | 42, 123, 456, 789, 1337       |
| Parallelisation   | Seeds executees en parallele par agent (ProcessPoolExecutor, spawn context) |

Chaque agent est entraine et teste 5 fois (une par seed). Les metriques sont agregees avec moyenne et ecart-type pour evaluer la stabilite.

## 4. Resultats

### 4.1 Tableau comparatif

| Agent      | Mean Reward     | Mean Steps     | Success Rate    | Training Time    |
|------------|-----------------|----------------|-----------------|------------------|
| random     | -769.2 +/- 10.4 | 196.2 +/- 1.4  | 0.0% +/- 0.0   | 12.7s +/- 0.4    |
| sarsa      | 7.8 +/- 0.2     | 13.2 +/- 0.2   | 100.0% +/- 0.0 | 2.7s +/- 0.0     |
| qlearning  | 7.9 +/- 0.2     | 13.1 +/- 0.2   | 100.0% +/- 0.0 | 2.6s +/- 0.0     |
| dqn        | 8.0 +/- 0.1     | 13.0 +/- 0.1   | 100.0% +/- 0.0 | 85.6s +/- 5.8    |

### 4.2 Analyse des resultats

**Random** : reward moyen de -769, 0% de succes, ~196 steps (proche du max 200). Confirme que l'environnement n'est pas resolvable par hasard et valide l'utilite de l'entrainement.

**SARSA vs Q-Learning** : performances quasi identiques (7.8 vs 7.9 reward, 100% succes). Sur un environnement deterministe et petit comme Taxi-v3, les deux convergent vers la meme politique optimale. L'avantage marginal de Q-Learning (off-policy, mise a jour plus agressive) est a peine visible. Le temps d'entrainement est identique (~2.7s).

**DQN** : performance finale legerement superieure (8.0 reward, ecart-type plus faible) mais temps d'entrainement 30x plus long (85.6s vs 2.7s). Le reseau de neurones est surdimensionne pour 500 etats discrets : une Q-table est plus efficace. Le DQN se justifie sur des espaces d'etats continus ou tres grands ou une table ne passe pas a l'echelle.

**Stabilite** : les ecarts-types faibles sur les 5 seeds confirment que les trois algorithmes sont reproductibles et non sensibles a l'initialisation.

### 4.3 Convergence

Les trois algorithmes convergent vers ~13 steps par episode (proche de l'optimal theorique). SARSA et Q-Learning convergent en quelques milliers d'episodes. DQN converge plus lentement du fait du reseau et du replay buffer a remplir.

## 5. Architecture logicielle

```
src/taxi_driver/
  agents/
    base.py         # BaseAgent (ABC) avec train/test/save/load
    tabular.py      # TabularAgent (Q-table, epsilon-greedy, partage SARSA/Q-Learning)
    sarsa.py        # SarsaAgent  - override _update() uniquement
    qlearning.py    # QLearningAgent - override _update() uniquement
    dqn.py          # DQNAgent (PyTorch, replay buffer, target network)
    random.py       # BruteForceAgent (baseline)
  core/
    config.py       # AgentConfig (seed, hyperparams)
    metrics.py      # TrainResult, TestResult, MetricsCollector
    plotting.py     # Plots de convergence, comparaison, epsilon
    serialization.py # Save/load .npz (Q-tables + poids reseau)
    callbacks.py    # Callback on_episode pour progress bars
  cli/              # Interface ligne de commande (train/test/benchmark)
  env/
    wrapper.py      # create_env() pour Taxi-v3
  benchmark.py      # Benchmark multi-agent multi-seed parallelise
```

La factorisation SARSA/Q-Learning dans `TabularAgent` garantit que les deux algorithmes partagent exactement la meme boucle d'entrainement, le meme epsilon-greedy, et les memes hyperparametres. Seule la methode `_update()` differe (1 ligne de code).

## 6. Conclusion

Sur Taxi-v3, les methodes tabulaires (SARSA, Q-Learning) sont optimales en termes de rapport performance/cout. DQN atteint la meme performance finale mais avec un surcout de calcul considerable (x30). Ce resultat est attendu : DQN est concu pour des environnements avec de grands espaces d'etats ou les methodes tabulaires ne sont plus viables. L'interet pedagogique de DQN sur Taxi-v3 est de valider l'implementation avant de l'appliquer a des problemes plus complexes.
