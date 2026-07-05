# 3. Protocole expérimental

## 3.1. Le système de seeds : ce qu'il fixe, et pourquoi deux seeds

Un seed unique pilote **tous** les générateurs d'un run d'entraînement : le flux d'états initiaux de l'env (`env.reset(seed)`), son espace d'actions (dont dépend l'agent random), les générateurs numpy des agents et torch pour le DQN (algorithmes déterministes activés).

L'évaluation utilise un **second seed, dérivé** (`seed + 10 000`) qui re-seed l'env au début de `test()`. Sans cela, les états de test seraient la simple continuation du flux aléatoire d'entraînement : changer le nombre d'épisodes d'entraînement changerait les états de test, et deux configurations ne seraient **pas comparables** — un biais rédhibitoire pour les sweeps d'hyperparamètres.

Implications, prouvées par des tests automatisés (`tests/test_reproducibility.py`) :

- deux runs from scratch à seed égal produisent des Q-tables/poids et des métriques **bit-identiques**, pour les 5 agents ;
- les états initiaux d'évaluation sont indépendants de la durée d'entraînement ;
- la contrainte liée aux états initiaux (l'échantillonnage de test ne couvre qu'un sous-ensemble aléatoire des 300 états possibles) est levée par le mode exhaustif ci-dessous.

## 3.2. KPIs : définitions et corrections

- **Succès** = le flag `terminated` de l'env (livraison effective). L'ancienne définition `reward > 0` classait en échec toute livraison en plus de ~20 pas ; la correction révèle par exemple que l'agent random réussit 5,1 % du temps — invisible auparavant.
- **Reward / steps moyens** sur épisodes de test greedy (ε n'intervient jamais au test), complétés par les pas moyens sur épisodes réussis seulement (les épisodes tronqués à 200 pas gonflent la moyenne des agents faibles).
- **Agrégats inter-seeds** : moyenne, écart-type d'échantillon (ddof=1), SEM et **IC95** (t de Student, n=5). Les métriques d'entraînement (exploration comprise) sont sérialisées séparément et jamais présentées comme des KPIs de performance.

## 3.3. Évaluation exhaustive : les 300 états initiaux

Plutôt que d'échantillonner 100 épisodes de test, le mode `--eval-mode exhaustive` joue **un épisode greedy depuis chacun des 300 états de départ valides** : le taux de succès devient exact (plus d'erreur d'échantillonnage), et chaque échec est localisable (position taxi, passager, destination) — ce qui s'avérera décisif pour l'analyse du DQN (§6).

## 3.4. Budget

10 000 épisodes d'entraînement, 5 seeds (42, 123, 456, 789, 1337), évaluation exhaustive, exécution séquentielle sur CPU.
