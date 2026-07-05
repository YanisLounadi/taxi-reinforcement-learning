# 6. La variance du DQN : hypothèses, expériences, verdict

**Mesure d'abord.** L'évaluation exhaustive révèle la signature exacte de la variance : Q-Learning produit la même politique optimale sur les 5 seeds ; le DQN produit **une politique différente par seed** — trois seeds optimaux (7,93), deux seeds avec des défauts localisés, au total **2 états initiaux sur 300** en échec (états 6 et 471, chacun sur 1 seed sur 5). La dispersion intra-seed est 2,5× celle du Q-Learning (std 6,47 vs 2,59 sur les 300 épisodes de test).

![Courbes d'entraînement par seed : les 5 seeds Q-Learning sont indiscernables, les 5 seeds DQN divergent visiblement](figures/variance_seeds_qlearning_vs_dqn.png)

**Trois hypothèses testées par sweep — trois réfutations.**

| Hypothèse | Test | Verdict |
|---|---|---|
| Target net trop espacé | freq ∈ {20·100·500} ép. | 20 ≡ 100 (7,69 vs 7,68) ; 500 **effondre** tout (−63,8) |
| Sync en steps plus stable | {250·1000·4000} steps | **Pire** partout (3,6 à 6,1), variance accrue |
| Surestimation du max | double_dqn ∈ {0·1} | Double DQN **dégrade** (6,55 ± 3,43 vs 7,68 ± 0,98) |

En détail : rafraîchir le target net 5× plus souvent ne change rien, mais 500 épisodes d'écart détruit l'apprentissage (cibles obsolètes) — le défaut 100 est dans la zone plate sûre. La sync en steps fait courir le target derrière une policy encore aléatoire en début d'entraînement. Et sur un env déterministe à récompenses bornées, la surestimation du max est marginale : Double DQN ne fait que ralentir la propagation des valeurs.

![Sweep `target_update_freq` (DQN) : la zone 20–100 épisodes est plate, 500 fait s'effondrer l'apprentissage](figures/sweep_target_update_freq_kpis.png)

**Cause retenue.** Par élimination et au vu de la signature : l'**initialisation aléatoire du réseau combinée à l'approximation de fonction**. La Q-table part de zéro et met à jour chaque état exactement ; le réseau part d'un tirage aléatoire par seed et généralise — chaque seed sculpte des frontières de décision légèrement différentes, et les états de départ peu visités peuvent rester mal résolus. Le temps d'entraînement variable (± 16 s) suit la même logique : trajectoires d'apprentissage différentes → épisodes plus ou moins longs → budget de calcul différent.

**Décision.** Aucun « correctif » appliqué : chaque variante candidate a été mesurée avant/après et aucune n'améliore le défaut actuel. La variance résiduelle (± 0,5 de reward, 2 états sur 300) est le prix structurel de l'approximation neuronale sur un problème que la tabulation résout exactement — et elle n'est mesurable que grâce à l'évaluation exhaustive.
