# 5. Hyperparamètres : justifiés par des sweeps, pas par intuition

Le mode `sweep` (benchmark d'un seul agent en faisant varier un paramètre, même protocole, éval exhaustive) remplace les justifications qualitatives par des mesures.

## 5.1. `alpha` : non critique sur un env déterministe

Sweep Q-Learning, α ∈ {0,05 · 0,1 · 0,3 · 0,5} : **performance finale identique** (7,93, 100 %, 13,07 pas partout) et vitesse de convergence équivalente (~7 100–7 800 épisodes pour atteindre 95 % du niveau final). Les transitions étant déterministes, les cibles TD sont peu bruitées et même α = 0,5 ne déstabilise rien. Le défaut 0,1 est un choix de prudence transférable, pas un réglage critique.

## 5.2. `epsilon_decay` : le paramètre dominant — et un piège de lecture

Sweep Q-Learning, decay ∈ {0,999 · 0,9995 · 0,9999} : les trois atteignent **100 % de succès au test**. Mais :

| decay | Convergence de la courbe d'entraînement | ε après 10 000 épisodes |
|---|---|---|
| 0,999 | ~4 300 épisodes | 0,01 (plancher) |
| 0,9995 (défaut) | ~7 800 épisodes | 0,01 |
| 0,9999 | jamais (dans le budget) | **≈ 0,37** |

Avec 0,9999, la courbe d'entraînement semble ne jamais converger… alors que la politique apprise est optimale : l'agent explore encore 37 % du temps pendant qu'on le regarde. C'est la démonstration concrète de pourquoi nos KPIs séparent strictement train (diagnostic, exploration comprise) et test (performance greedy) — confondre les deux ferait rejeter une configuration parfaitement fonctionnelle.

## 5.3. Configuration retenue

γ = 0,99 (le +20 final vu du départ vaut 0,99¹³ × 20 ≈ 17,5, contre 0,5¹³ × 20 ≈ 0,002 avec γ = 0,5 : sans discount élevé, l'agent ne planifie pas) ; α = 0,1 ; ε : 1,0 → 0,01, decay 0,9995 (plancher atteint vers l'épisode 9 200, exploration longue nécessaire pour visiter les états rares). Le reward de Taxi-v3 est déjà dense et bien structuré ; aucun reward shaping n'est appliqué — une récompense intermédiaire artificielle risquerait de biaiser la politique.
