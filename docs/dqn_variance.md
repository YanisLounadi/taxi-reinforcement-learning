# Pourquoi le DQN présente-t-il une variance plus forte que les méthodes tabulaires ?

> Synthèse de l'investigation S3-01. Runs de référence : `2026-07-03_official_v2`
> (benchmark officiel, 5 seeds, éval exhaustive 300 états) et les sweeps
> `sweep_dqn_target_episodes`, `sweep_dqn_target_steps`, `sweep_dqn_double`
> (3 seeds chacun, éval exhaustive). Tous reproductibles via la CLI.

## 1. D'abord, mesurer : la variance est réelle mais localisée

Sur le benchmark officiel (protocole corrigé : seed d'éval découplé, succès via
`terminated`, IC95 sur écart-type d'échantillon) :

| Mesure | Q-Learning | DQN |
|---|---|---|
| Reward test, dispersion inter-seeds (std, n=5) | **0,000** (7,93 sur chaque seed) | **0,371** (de 7,23 à 7,93) |
| Reward test, dispersion intra-seed (std des 300 épisodes) | 2,59 | 6,47 (×2,5) |
| Temps d'entraînement | 3,1 s ± 0,0 | 100,3 s ± 16,4 (IC95) |
| États initiaux en échec (sur 300, cumul 5 seeds) | 0 | 2 (états 6 et 471, chacun sur 1 seed/5) |

Lecture : Q-Learning converge vers **la même politique optimale sur chaque
seed** (Q-table initialisée à zéro, mises à jour exactes par état). Le DQN,
lui, produit **une politique légèrement différente par seed** — certains seeds
atteignent l'optimal (7,93), d'autres gardent des défauts localisés sur 1 à 2
états de départ rarement visités. C'est une variance de *politique finale*,
pas un bruit d'évaluation (l'éval est greedy et exhaustive).

## 2. Ensuite, tester les suspects habituels — tous réfutés

Trois hypothèses issues de l'audit du code, testées par sweep (3 seeds,
10 000 épisodes, éval exhaustive) :

### H1 — « Le target net rafraîchi tous les 100 épisodes est trop espacé » ✗

| `target_update_freq` (épisodes) | Reward (± IC95) | Succès |
|---|---|---|
| 20 | 7,69 ± 1,00 | 99,89 % |
| **100 (défaut)** | **7,68 ± 0,98** | **99,89 %** |
| 500 | −63,78 ± 189,04 | 65,56 % |

Rafraîchir 5× plus souvent (20) ne change strictement rien — ni la moyenne ni
la variance. En revanche 500 fait **s'effondrer** l'apprentissage (cibles
obsolètes pendant des milliers de transitions). La sensibilité est asymétrique :
le défaut 100 est dans la zone plate et sûre.

### H2 — « Synchroniser en steps plutôt qu'en épisodes serait plus stable » ✗

| `target_update_freq_steps` | Reward (± IC95) | Succès |
|---|---|---|
| 250 | 3,60 ± 3,53 | 97,89 % |
| 1000 | 5,42 ± 5,19 | 98,78 % |
| 4000 | 6,11 ± 6,41 | 99,11 % |

Toutes les variantes en steps font **moins bien** que la base en épisodes
(7,68) et avec **plus** de variance. En début d'entraînement les épisodes durent
~200 steps : une sync tous les 250–1000 steps fait courir le target net après
une policy encore aléatoire, ce qui bruite les cibles au moment où le replay
buffer est le moins informatif.

### H3 — « Le biais de surestimation du max (single DQN) → Double DQN » ✗

| `double_dqn` | Reward (± IC95) | Succès |
|---|---|---|
| **0 (défaut)** | **7,68 ± 0,98** | **99,89 %** |
| 1 | 6,55 ± 3,43 | 99,33 % |

Double DQN dégrade la moyenne **et** triple l'IC. Sur un env déterministe à
récompenses bornées, la surestimation du max est marginale ; le découplage
sélection/évaluation ne fait que ralentir la propagation des valeurs.

## 3. Verdict

La variance du DQN sur Taxi-v3 ne vient **ni** de la cadence du target net
(dans la zone raisonnable), **ni** du biais du max. Par élimination et au vu de
la signature observée (politiques finales différentes par seed, défauts
localisés sur des états rares), la cause dominante est **l'initialisation
aléatoire du réseau (embedding + couches) combinée à l'approximation de
fonction** : contrairement à la Q-table (init à zéro, une case par état, mise à
jour exacte), chaque seed sculpte des frontières de décision légèrement
différentes, et les états de départ peu visités pendant l'exploration peuvent
rester mal résolus sur certains seeds. Le coût variable de l'entraînement
(100 s ± 16) suit la même logique : des trajectoires d'apprentissage
différentes → des longueurs d'épisodes différentes → des budgets de calcul
différents.

## 4. Décision (S3-02)

**Aucun correctif appliqué — les défauts actuels sont les meilleurs testés.**
Chaque variante candidate a été mesurée avant/après et aucune n'améliore ni la
moyenne ni la variance ; `target_update_freq=100` (épisodes) et single-DQN sont
conservés. Les leviers `double_dqn` et `target_update_freq_steps` restent
disponibles comme hyperparamètres pour reproduire l'étude. C'est le résultat
honnête à présenter : la variance résiduelle (±0,4 de reward, 2 états sur 300)
est le prix structurel de l'approximation neuronale sur un problème que les
méthodes tabulaires résolvent exactement — et elle se voit uniquement parce que
l'évaluation exhaustive la rend mesurable.
