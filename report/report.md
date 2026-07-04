# Taxi Driver — Rapport de projet
### Apprentissage par renforcement sur Taxi-v3

**Auteur** : Arman Yigit
**Cours** : Intelligence Artificielle — Taxi Driver
**Date** : Juillet 2026

---

## Sommaire

1. [Le problème](#1-le-problème)
2. [Algorithmes implémentés](#2-algorithmes-implémentés)
3. [Les 3 modes du programme](#3-les-3-modes-du-programme)
4. [Résultats du benchmark](#4-résultats-du-benchmark)
5. [Recherche d'hyperparamètres](#5-recherche-dhyperparamètres)
6. [Mode time-limited : apprendre dans un temps donné](#6-mode-time-limited--apprendre-dans-un-temps-donné)
7. [Q-Learning vs SARSA](#7-q-learning-vs-sarsa)
8. [Limites et pistes d'amélioration](#8-limites-et-pistes-damélioration)
9. [Conclusion](#9-conclusion)

---

## 1. Le problème

Taxi-v3 (Gymnasium) est un jeu de grille 5×5 : un taxi doit aller chercher un passager à l'un
de 4 points de dépôt (R, G, Y, B) et le déposer à sa destination, elle aussi choisie parmi ces 4
points.

| Propriété | Valeur |
|---|---|
| Espace d'états | 500 (25 positions du taxi × 5 positions du passager [4 points + "dans le taxi"] × 4 destinations) |
| Espace d'actions | 6 : Sud, Nord, Est, Ouest, Pickup, Dropoff |
| Récompenses | +20 dépôt réussi · −1 par déplacement · −10 pickup/dropoff illégal |
| Limite d'épisode | l'environnement Gymnasium tronque à 200 pas |

Un point qui m'a fait perdre du temps au début : je m'attendais à voir mon agent aléatoire
tourner autour de 350 pas, comme l'exemple donné dans le sujet. En réalité l'environnement
`Taxi-v3` de Gymnasium tronque automatiquement à 200 pas (`TimeLimit` wrapper), donc un agent
qui erre sans jamais réussir plafonne à 200, pas 350. Mes premiers jets de documentation
citaient encore le chiffre du sujet sans l'avoir vérifié sur mes propres runs — je l'ai corrigé
une fois que j'ai comparé aux vrais chiffres produits par mon code (voir §4).

## 2. Algorithmes implémentés

### 2.1 Brute Force (`algorithms/brute_force.py`)

Un agent qui tire ses actions au hasard, sans aucune mise à jour. Il sert uniquement de
référence : si mon agent entraîné ne fait pas radicalement mieux que ça, c'est qu'il n'a rien
appris.

### 2.2 Q-Learning (`algorithms/q_learning.py`)

Algorithme *model-free*, *off-policy*, à base de table. Il maintient une Q-table de taille
500 × 6 et la met à jour à chaque pas avec la règle de Bellman :

```
Q(s, a) ← Q(s, a) + α [ r + γ · max_a' Q(s', a') − Q(s, a) ]
```

Le choix d'action suit une politique ε-greedy : avec probabilité ε on explore (action
aléatoire), sinon on prend l'action de plus grande valeur connue. ε démarre à 1.0 et décroît
d'un facteur `epsilon_decay` après chaque épisode, jusqu'à un plancher `epsilon_min`.

J'ai choisi le Q-Learning tabulaire plutôt qu'un DQN parce que Taxi-v3 n'a que 500 états
discrets : une table tient largement en mémoire et converge en quelques secondes. Un réseau de
neurones se justifierait si l'espace d'états explosait (ce que je discute au §8 avec
l'extension à 2 passagers).

### 2.3 SARSA (`algorithms/sarsa.py`)

Ajouté en plus du strict nécessaire pour avoir un vrai point de comparaison algorithmique
(le sujet le propose en bonus). Structure quasi identique au Q-Learning — seule la ligne de
mise à jour change :

```
Q(s, a) ← Q(s, a) + α [ r + γ · Q(s', a') − Q(s, a) ]
```

où `a'` est l'action **réellement jouée** au pas suivant (donc éventuellement une action
d'exploration), pas la meilleure action possible. C'est la différence entre on-policy (SARSA
apprend la valeur de la politique qu'il suit vraiment, exploration comprise) et off-policy
(Q-Learning apprend la valeur de la politique optimale, même s'il explore encore). Les
résultats de cette comparaison sont au §7.

## 3. Les 3 modes du programme

Le sujet impose au moins un mode *user* et un mode *time-limited*. J'ai gardé un troisième mode
*benchmark* pour produire toutes les données de ce rapport en une seule commande.

- **`python main.py --mode user`** : je choisis moi-même α, γ, ε, epsilon_decay, et le nombre
  d'épisodes d'entraînement/test au lancement. Utile pour tester une intuition rapidement.
- **`python main.py --mode time_limited`** : je donne un **budget de temps en secondes** (pas
  un nombre d'épisodes) et le programme entraîne avec les paramètres optimisés jusqu'à ce que
  ce budget soit écoulé, puis teste la politique obtenue. Voir §6 pour les résultats.
- **`python main.py --mode benchmark`** : entraîne et teste Brute Force, Q-Learning (défaut),
  Q-Learning (optimisé) et SARSA à la suite, avec les mêmes épisodes de test, et génère tous les
  graphiques de comparaison. C'est ce mode qui a produit les chiffres du §4.

Dans les trois modes, le nombre d'épisodes d'entraînement et de test est demandé à
l'utilisateur au lancement (avec une valeur par défaut), comme demandé dans le sujet. Chaque
mode affiche le temps moyen, la récompense moyenne, et propose d'afficher des épisodes en
direct à la fin.

## 4. Résultats du benchmark

Chiffres obtenus avec `python main.py --mode benchmark` — 10 000 épisodes d'entraînement,
100 épisodes de test, paramètres par défaut de `config/parameters.py`.

| Algorithme | Étapes moy. | Récompense moy. | Écart-type (étapes) |
|---|---|---|---|
| Brute Force | 196.66 | −766.30 | 17.55 |
| Q-Learning (défaut) | 13.04 | 7.96 | 2.75 |
| Q-Learning (optimisé) | 13.29 | 7.71 | 2.49 |
| SARSA (optimisé) | 13.41 | 7.59 | 2.96 |

![Comparaison des étapes](figures/comparison_steps.png)

*Nombre moyen d'étapes par algorithme sur 100 épisodes de test.*

![Comparaison des récompenses](figures/comparison_rewards.png)

*Récompense moyenne par algorithme.*

![Courbes d'entraînement](figures/comparison_training.png)

*Progression du nombre d'étapes et de la récompense pendant l'entraînement, pour les 3 agents
apprenants.*

Brute Force à 196.66 pas confirme que l'environnement tronque bien à 200 : sur 100 épisodes, il
ne termine quasiment jamais la course avant la coupure. Le Q-Learning fait passer ça à ~13 pas,
soit une réduction de **93.2%** et un facteur **14.8×** plus rapide.

Ce qui m'a surpris en préparant ce rapport : le Q-Learning "optimisé" (13.29 pas) ne fait pas
mieux que le Q-Learning "par défaut" (13.04 pas) sur ce test précis — l'écart est dans le bruit
de mesure (100 épisodes de test seulement, écarts-types proches de 2.5-3 pas). Mes anciennes
notes affirmaient une amélioration de 60% entre les deux, ce qui ne correspond à rien de ce que
mon code produit réellement. En creusant avec le sweep du §5, la raison devient claire : sur un
environnement aussi petit et déterministe que Taxi-v3, α et γ ont très peu d'impact sur la
performance finale — les deux jeux de paramètres convergent vers (à peu près) la même politique
quasi-optimale. Le vrai levier, c'est `epsilon_decay`, qui contrôle la vitesse à laquelle
l'agent arrête d'explorer.

## 5. Recherche d'hyperparamètres

Plutôt que de choisir `Q_LEARNING_OPTIMIZED_PARAMS` à l'intuition, j'ai écrit
`sweep_hyperparameters.py` qui entraîne un agent frais pour chaque valeur testée (8 000
épisodes, 200 épisodes de test à chaque fois) et mesure deux choses : la performance finale, et
l'épisode approximatif où l'agent atteint 95% de son niveau final (vitesse de convergence).

### 5.1 Learning rate (α)

| α | Étapes (test) | Récompense (test) | Convergence (épisode) |
|---|---|---|---|
| 0.1 | 12.78 | 8.22 | 6722 |
| 0.3 | 13.31 | 7.70 | 6903 |
| 0.5 | 13.02 | 7.99 | 6050 |
| 0.7 | 12.80 | 8.20 | 6588 |
| 0.9 | 12.95 | 8.05 | 6562 |

![Sweep learning rate](figures/sweep_learning_rate.png)

Les 5 valeurs donnent des résultats quasiment indiscernables (12.8 à 13.3 pas, toutes autour de
la politique optimale). Sur un environnement aux transitions déterministes, les cibles TD ne
sont pas bruitées par un environnement stochastique, donc même un α élevé (0.9) ne déstabilise
rien. Conclusion honnête : α n'est pas un paramètre critique ici — je garde 0.7 par prudence
plus que par nécessité mesurée.

### 5.2 Discount factor (γ)

| γ | Étapes (test) | Récompense (test) | Convergence (épisode) |
|---|---|---|---|
| 0.80 | 12.93 | 8.07 | 6858 |
| 0.90 | 12.96 | 8.04 | 6831 |
| 0.95 | 12.98 | 8.03 | 6316 |
| 0.99 | 13.09 | 7.91 | 6805 |

![Sweep discount factor](figures/sweep_discount_factor.png)

Même constat : sur cet horizon court (~13 pas), même un γ assez bas comme 0.8 laisse encore
suffisamment de poids aux récompenses futures pour bien planifier. Je garde 0.95 comme valeur
raisonnable, mais sans que le sweep ne me force la main.

### 5.3 Epsilon decay — le paramètre qui compte vraiment

| decay | Étapes (test) | Récompense (test) | ε final | Convergence (épisode) |
|---|---|---|---|---|
| 0.990 | 13.33 | 7.67 | 0.01 (plancher) | 403 |
| 0.995 | 13.72 | 7.28 | 0.01 (plancher) | 652 |
| 0.9995 | 13.01 | 7.99 | 0.018 | 6178 |
| 0.9999 | 12.69 | 8.32 | 0.449 | jamais atteint (dans le budget de 8000 épisodes) |

![Sweep epsilon decay](figures/sweep_epsilon_decay.png)

C'est le seul paramètre où j'ai vu une vraie différence de comportement. Avec `decay=0.9999`,
la courbe de récompense pendant l'entraînement semble ne jamais se stabiliser — ε est encore à
0.45 après 8000 épisodes, donc l'agent explore encore près d'une fois sur deux. Pourtant, en
test (où ε ne compte pas, l'agent joue greedy), c'est la config qui donne le **meilleur**
résultat (12.69 pas). Ça illustre bien pourquoi il ne faut jamais juger la qualité d'une
politique sur les métriques d'entraînement : elles mesurent un mélange d'exploration et
d'exploitation, pas la politique apprise. `0.9995` reste mon choix par défaut car il converge
dans un temps raisonnable (~6000 épisodes) tout en laissant assez d'exploration pour visiter les
états rares, mais `0.9999` a un mérite réel si on a le budget d'entraînement pour se le
permettre.

## 6. Mode time-limited : apprendre dans un temps donné

Le sujet demande un mode où l'agent utilise des paramètres optimisés pour réduire le nombre de
pas **dans un temps donné**, plutôt qu'un nombre d'épisodes fixé à l'avance. Concrètement,
`QLearningAgent.train_time_limited()` boucle sur des épisodes tant que le budget de temps n'est
pas écoulé, sans savoir à l'avance combien d'épisodes ça représente.

Avec un budget de **20 secondes** (paramètres optimisés) :

| Métrique | Valeur |
|---|---|
| Épisodes joués dans le budget | 163 635 |
| Étapes moyennes au test (100 épisodes) | 13.14 |
| Récompense moyenne au test | 7.86 |
| Comparé à Brute Force | −93.3% d'étapes, ×14.99 plus rapide |

![Entraînement borné dans le temps](figures/time_limited_training.png)

![Décroissance d'epsilon (time-limited)](figures/time_limited_epsilon_decay.png)

20 secondes suffisent largement à atteindre la politique quasi-optimale sur cet environnement —
sans surprise vu que le sweep du §5 montre une convergence dès ~6000 épisodes, et qu'on en joue
ici 27 fois plus. L'intérêt de ce mode serait surtout visible sur un budget beaucoup plus court
(1-2 secondes) ou sur un environnement plus grand où la convergence prend plus de temps que le
budget disponible ; je n'ai pas eu l'occasion de tester ce cas de figure dans le temps imparti
pour ce rapport.

## 7. Q-Learning vs SARSA

Le sujet propose en bonus de comparer à un second algorithme. J'ai choisi SARSA car il partage
exactement la même infrastructure que mon Q-Learning (même Q-table, même boucle, mêmes
hyperparamètres) — la seule différence mesurée vient donc de la règle de mise à jour
(on-policy vs off-policy), pas d'un biais de configuration.

| | Q-Learning (optimisé) | SARSA (mêmes paramètres) |
|---|---|---|
| Étapes moyennes | 13.29 | 13.41 |
| Récompense moyenne | 7.71 | 7.59 |
| Écart-type (étapes) | 2.49 | 2.96 |

Les deux convergent vers une politique quasiment identique. C'est cohérent avec la théorie :
une fois que ε est retombé à son plancher (0.01), la politique suivie par SARSA est presque
toujours gloutonne, donc sa cible `Q(s', a')` colle à celle du Q-Learning `max Q(s', ·)`
la plupart du temps. La légère différence restante (13.29 vs 13.41 pas, écart-type un peu plus
élevé pour SARSA) vient des 1% de pas où SARSA explore encore pendant l'entraînement et met à
jour sa table sur une action sous-optimale — sur un environnement plus risqué (falaises, pièges),
cet écart serait bien plus marqué, SARSA ayant tendance à apprendre des politiques plus
prudentes puisqu'il tient compte du risque de sa propre exploration. Sur Taxi-v3, qui n'a pas
d'état "dangereux" au sens propre, ça ne se voit presque pas.

## 8. Limites et pistes d'amélioration

- **La Q-table ne passe pas à l'échelle.** Elle fonctionne parce que Taxi-v3 n'a que 500 états.
  L'extension proposée dans le sujet (2 passagers, 4 destinations chacun) ferait exploser
  l'espace d'états et rendrait une table beaucoup plus coûteuse à remplir — ce serait le bon
  moment pour passer à une approximation de fonction (DQN). Je ne l'ai pas implémentée dans ce
  rapport, faute de temps, mais l'architecture actuelle (agents interchangeables partageant la
  même interface `train`/`test`/`save_model`) est pensée pour qu'on puisse en ajouter un sans
  tout réécrire.
- **Le sweep n'utilise qu'un seul run par configuration.** Les écarts que je mesure (par
  exemple 12.78 vs 13.31 pas selon α) sont plus petits que la variance naturelle d'un run à
  l'autre sur seulement 200 épisodes de test — pour être rigoureux, il faudrait répéter chaque
  configuration sur plusieurs graines aléatoires et comparer des intervalles de confiance plutôt
  que des moyennes ponctuelles. Je n'ai pas eu le temps de mettre ça en place ici, mais je m'en
  suis tenu à un langage prudent dans mes conclusions (« pas d'effet mesurable » plutôt que
  « aucun effet ») pour cette raison.
- **Le mode time-limited n'a été testé qu'avec un budget de 20 secondes**, largement suffisant
  pour cet environnement. Un budget plus court (1-2 secondes) montrerait probablement un
  compromis plus net entre temps disponible et qualité de la politique.

## 9. Conclusion

Le Q-Learning tabulaire résout Taxi-v3 sans difficulté : on passe de ~197 pas (agent aléatoire)
à ~13 pas (proche de l'optimal théorique) en quelques milliers d'épisodes, soit quelques
secondes de calcul. Le sweep d'hyperparamètres m'a appris quelque chose que je n'aurais pas
deviné en partant seulement de l'intuition : sur un environnement aussi petit et déterministe,
le choix précis de α et γ compte beaucoup moins que ce que je pensais au départ — c'est
`epsilon_decay` qui pilote vraiment la vitesse de convergence, et encore, sans jamais empêcher
l'agent d'atteindre une bonne politique au final. La comparaison avec SARSA confirme la théorie
sur on-policy vs off-policy, sans faire une grande différence pratique ici puisque Taxi-v3 n'a
pas d'état vraiment risqué à éviter.

### Références

- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction*.
- Watkins, C. J. C. H., & Dayan, P. (1992). *Q-learning*. Machine Learning, 8, 279-292.
- Documentation Gymnasium : https://gymnasium.farama.org/environments/toy_text/taxi/
