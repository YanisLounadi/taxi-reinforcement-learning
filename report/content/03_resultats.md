# 4. Résultats

## 4.1. Benchmark officiel

![Sortie du benchmark officiel `2026-07-03_official_v2` — moyennes ± IC95 sur 5 seeds, succès mesuré sur les 300 états initiaux](figures/benchmark_table.png)

![Convergence des cinq agents (reward par épisode, moyenne glissante ; ruban = IC95 sur 5 seeds)](figures/benchmark_convergence.png)

## 4.2. Lecture

**Monte Carlo apprend, mais paie sa variance.** 99,5 % de succès et 15,2 pas : il résout 299 états sur 300 mais avec des trajets légèrement plus longs que les méthodes TD. La variance de ses cibles (retours complets) et l'apprentissage différé en fin d'épisode ralentissent la propagation de l'information — c'est exactement le défaut que TD corrige.

**SARSA et Q-Learning convergent vers la politique optimale exacte** — 7,9 de reward et 13,1 pas *sur chacun des 5 seeds* (IC95 = 0,0). Sur un env déterministe et petit, on-policy vs off-policy ne fait plus de différence une fois ε retombé.

**Le DQN atteint 99,9 % mais pas 100 %, avec de la variance** : reward entre 7,23 et 7,93 selon le seed, temps d'entraînement 100 s ± 16. C'est ~30× plus lent que la Q-table pour un résultat légèrement inférieur — attendu : le réseau se justifie quand la table ne passe pas à l'échelle, pas sur 500 états. La variance, elle, méritait une investigation (§6).
