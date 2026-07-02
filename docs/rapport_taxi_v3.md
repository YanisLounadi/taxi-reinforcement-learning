# Rapport : Apprentissage par Renforcement sur Taxi-v3

> Tous les chiffres de ce rapport proviennent de runs tracés et reproductibles :
> le benchmark officiel `2026-07-03_official_v2` (5 agents × 5 seeds ×
> 10 000 épisodes, évaluation exhaustive) et les sweeps `sweep_qlearning_alpha`,
> `sweep_qlearning_epsdecay`, `sweep_dqn_target_episodes`,
> `sweep_dqn_target_steps`, `sweep_dqn_double`. Chaque run est rejouable via la
> CLI (commande archivée dans son `manifest.json`).

## 1. Le problème

**Taxi-v3** (Gymnasium) : un taxi navigue dans une grille 5×5 pour prendre un
passager à l'un de 4 dépôts et le déposer à sa destination.

| Propriété | Valeur |
|---|---|
| Espace d'états | 500 encodés — dont **300 états initiaux valides** (25 positions taxi × 4 dépôts passager × 3 destinations ≠ passager) |
| Espace d'actions | 6 (sud, nord, est, ouest, prendre, déposer) |
| Récompenses | +20 dépôt réussi · −1 par pas · −10 action illégale |
| Dynamique | Déterministe, troncature à 200 pas |

Le problème n'est pas résolvable par hasard : notre baseline aléatoire livre le
passager dans seulement **5,1 %** des épisodes (en errant assez longtemps), avec
un reward moyen de **−771,6**. Tout l'enjeu est d'apprendre une politique qui
livre en ~13 pas — l'optimal moyen.

## 2. Cinq algorithmes, un fil narratif

Chaque algorithme répond à une limite du précédent. Tous partagent la même
infrastructure (boucle ε-greedy, métriques, sérialisation), ce qui garantit que
les différences mesurées viennent de l'algorithme, pas du harnais.

### 2.1 Random (baseline)

Actions uniformes. Sert de plancher de référence et valide le protocole.

### 2.2 Monte Carlo (on-policy, first-visit)

Premier algorithme *apprenant* : il joue un épisode complet, calcule le retour
réel actualisé `G_t` de chaque pas, puis met à jour `Q(s,a) ← Q(s,a) + α(G_t −
Q(s,a))` pour la première visite de chaque paire. Cibles **sans biais** (aucun
bootstrap) mais à **forte variance** : `G` accumule le hasard de tout le reste
de l'épisode — en début d'entraînement, 200 pas quasi aléatoires. Nous
utilisons un pas constant α plutôt qu'une moyenne des retours, car la politique
s'améliore en cours d'entraînement : les épisodes récents sont plus
représentatifs.

### 2.3 SARSA (on-policy TD)

Réponse à la variance de Monte Carlo : apprendre **à chaque pas** en bootstrappant
sur l'estimation suivante — `Q(s,a) ← Q(s,a) + α[r + γ·Q(s',a') − Q(s,a)]`, où
`a'` est l'action réellement choisie (exploration comprise).

### 2.4 Q-Learning (off-policy TD)

Même règle, mais la cible utilise la **meilleure** action suivante
(`max_a' Q(s',a')`) : on apprend la politique optimale indépendamment de la
politique d'exploration. SARSA et Q-Learning partagent exactement les mêmes
hyperparamètres — toute différence mesurée est attribuable à on-policy vs
off-policy, pas au tuning.

### 2.5 Deep Q-Network (DQN)

Remplace la Q-table par un réseau : que se passe-t-il quand on *approxime* au
lieu de tabuler ? Architecture réelle du code :

```
état discret → nn.Embedding(500, 64) → ReLU → Linear(64, 64) → ReLU → Linear(64, 6)
```

L'état n'est **pas** encodé en one-hot : une couche `Embedding` apprend
directement un vecteur de dimension 64 par état (équivalent fonctionnel d'une
couche linéaire sur one-hot, sans matérialiser le vecteur creux). S'y ajoutent
un replay buffer (10 000 transitions), un target network synchronisé tous les
100 épisodes, Adam (lr 0,001), batch 64, une optimisation tous les 4 pas et un
gradient clipping à 1,0.

## 3. Protocole expérimental

### 3.1 Le système de seeds : ce qu'il fixe, et pourquoi deux seeds

Un seed unique pilote **tous** les générateurs d'un run d'entraînement : le
flux d'états initiaux de l'env (`env.reset(seed)`), son espace d'actions (dont
dépend l'agent random), les générateurs numpy des agents et torch pour le DQN
(algorithmes déterministes activés).

L'évaluation utilise un **second seed, dérivé** (`seed + 10 000`) qui re-seed
l'env au début de `test()`. Sans cela, les états de test seraient la simple
continuation du flux aléatoire d'entraînement : changer le nombre d'épisodes
d'entraînement changerait les états de test, et deux configurations ne seraient
**pas comparables** — un biais rédhibitoire pour les sweeps d'hyperparamètres.

Implications, prouvées par des tests automatisés (`tests/test_reproducibility.py`) :
- deux runs from scratch à seed égal produisent des Q-tables/poids et des
  métriques **bit-identiques**, pour les 5 agents ;
- les états initiaux d'évaluation sont indépendants de la durée d'entraînement ;
- la contrainte liée aux états initiaux (l'échantillonnage de test ne couvre
  qu'un sous-ensemble aléatoire des 300 états possibles) est levée par le mode
  exhaustif ci-dessous.

### 3.2 KPIs : définitions et corrections

- **Succès** = le flag `terminated` de l'env (livraison effective). L'ancienne
  définition `reward > 0` classait en échec toute livraison en plus de ~20 pas ;
  la correction révèle par exemple que l'agent random réussit 5,1 % du temps —
  invisible auparavant.
- **Reward / steps moyens** sur épisodes de test greedy (ε n'intervient jamais
  au test), complétés par `mean_steps_success` (pas moyens sur épisodes réussis
  seulement, car les épisodes tronqués à 200 pas gonflent la moyenne des agents
  faibles).
- **Agrégats inter-seeds** : moyenne, écart-type d'échantillon (ddof=1), SEM et
  **IC95** (t de Student, n=5). Les métriques d'entraînement (exploration
  comprise) sont sérialisées séparément et jamais présentées comme des KPIs de
  performance.

### 3.3 Évaluation exhaustive : les 300 états initiaux

Plutôt que d'échantillonner 100 épisodes de test, le mode `--eval-mode
exhaustive` joue **un épisode greedy depuis chacun des 300 états de départ
valides** : le taux de succès devient exact (plus d'erreur d'échantillonnage),
et chaque échec est localisable (position taxi, passager, destination) — ce qui
s'avérera décisif pour l'analyse du DQN (§6).

### 3.4 Budget

10 000 épisodes d'entraînement, 5 seeds (42, 123, 456, 789, 1337), évaluation
exhaustive, exécution séquentielle sur CPU.

## 4. Résultats

### 4.1 Benchmark officiel (run `2026-07-03_official_v2`)

| Agent | Mean Reward (± IC95) | Mean Steps | Succès (300 états) | Temps d'entraînement |
|---|---|---|---|---|
| random | −771,6 ± 7,2 | 196,5 | 5,1 % ± 1,2 | 15,1 s |
| montecarlo | 5,6 ± 1,2 | 15,2 | 99,5 % ± 0,6 | 3,0 s |
| sarsa | 7,9 ± 0,0 | 13,1 | 100,0 % ± 0,0 | 3,1 s |
| qlearning | 7,9 ± 0,0 | 13,1 | 100,0 % ± 0,0 | 3,1 s |
| dqn | 7,6 ± 0,5 | 13,3 | 99,9 % ± 0,2 | 100,3 s ± 16,4 |

### 4.2 Lecture

**Monte Carlo apprend, mais paie sa variance.** 99,5 % de succès et 15,2 pas :
il résout 299 états sur 300 mais avec des trajets légèrement plus longs que les
méthodes TD. La variance de ses cibles (retours complets) et l'apprentissage
différé en fin d'épisode ralentissent la propagation de l'information — c'est
exactement le défaut que TD corrige.

**SARSA et Q-Learning convergent vers la politique optimale exacte** — 7,9 de
reward et 13,1 pas *sur chacun des 5 seeds* (IC95 = 0,0). Sur un env
déterministe et petit, on-policy vs off-policy ne fait plus de différence une
fois ε retombé.

**Le DQN atteint 99,9 % mais pas 100 %, avec de la variance** : reward entre
7,23 et 7,93 selon le seed, temps d'entraînement 100 s ± 16. C'est ~30× plus
lent que la Q-table pour un résultat légèrement inférieur — attendu : le réseau
se justifie quand la table ne passe pas à l'échelle, pas sur 500 états. La
variance, elle, méritait une investigation (§6).

## 5. Hyperparamètres : justifiés par des sweeps, pas par intuition

Le mode `sweep` (benchmark d'un seul agent en faisant varier un paramètre,
même protocole, éval exhaustive) remplace les justifications qualitatives par
des mesures.

### 5.1 `alpha` : non critique sur un env déterministe

Sweep Q-Learning, α ∈ {0,05 · 0,1 · 0,3 · 0,5} : **performance finale
identique** (7,93, 100 %, 13,07 pas partout) et vitesse de convergence
équivalente (~7 100–7 800 épisodes pour atteindre 95 % du niveau final). Les
transitions étant déterministes, les cibles TD sont peu bruitées et même
α = 0,5 ne déstabilise rien. Le défaut 0,1 est un choix de prudence
transférable, pas un réglage critique.

### 5.2 `epsilon_decay` : le paramètre dominant — et un piège de lecture

Sweep Q-Learning, decay ∈ {0,999 · 0,9995 · 0,9999} : les trois atteignent
**100 % de succès au test**. Mais :

| decay | Convergence de la courbe d'entraînement | ε après 10 000 épisodes |
|---|---|---|
| 0,999 | ~4 300 épisodes | 0,01 (plancher) |
| 0,9995 (défaut) | ~7 800 épisodes | 0,01 |
| 0,9999 | jamais (dans le budget) | **≈ 0,37** |

Avec 0,9999, la courbe d'entraînement semble ne jamais converger… alors que la
politique apprise est optimale : l'agent explore encore 37 % du temps pendant
qu'on le regarde. C'est la démonstration concrète de pourquoi nos KPIs séparent
strictement train (diagnostic, exploration comprise) et test (performance
greedy) — confondre les deux ferait rejeter une configuration parfaitement
fonctionnelle.

### 5.3 Configuration retenue

γ = 0,99 (le +20 final vu du départ vaut 0,99¹³ × 20 ≈ 17,5, contre
0,5¹³ × 20 ≈ 0,002 avec γ = 0,5 : sans discount élevé, l'agent ne planifie
pas) ; α = 0,1 ; ε : 1,0 → 0,01, decay 0,9995 (plancher atteint vers l'épisode
9 200, exploration longue nécessaire pour visiter les états rares). Le reward
de Taxi-v3 est déjà dense et bien structuré ; aucun reward shaping n'est
appliqué — une récompense intermédiaire artificielle risquerait de biaiser la
politique.

## 6. La variance du DQN : hypothèses, expériences, verdict

*(Synthèse ; détails et tableaux complets dans `docs/dqn_variance.md`.)*

**Mesure d'abord.** L'évaluation exhaustive révèle la signature exacte de la
variance : Q-Learning produit la même politique optimale sur les 5 seeds ;
le DQN produit **une politique différente par seed** — trois seeds optimaux
(7,93), deux seeds avec des défauts localisés, au total **2 états initiaux sur
300** en échec (états 6 et 471, chacun sur 1 seed sur 5). La dispersion
intra-seed est 2,5× celle du Q-Learning (std 6,47 vs 2,59 sur les 300 épisodes
de test).

**Trois hypothèses testées par sweep — trois réfutations.**

| Hypothèse | Test | Verdict |
|---|---|---|
| Target net trop espacé (100 épisodes) | freq ∈ {20 · 100 · 500} | 20 ≡ 100 (7,69 vs 7,68) ; 500 **effondre** l'apprentissage (−63,8, succès 66 %). Le défaut est dans la zone plate sûre. |
| Sync en steps plus stable qu'en épisodes | steps ∈ {250 · 1000 · 4000} | Toutes les variantes font **moins bien** (3,6 à 6,1) avec **plus** de variance : en début d'entraînement le target course une policy encore aléatoire. |
| Biais de surestimation du max → Double DQN | double_dqn ∈ {0 · 1} | Double DQN **dégrade** (6,55 ± 3,43 vs 7,68 ± 0,98) : sur un env déterministe à récompenses bornées, la surestimation est marginale. |

**Cause retenue.** Par élimination et au vu de la signature : l'**initialisation
aléatoire du réseau combinée à l'approximation de fonction**. La Q-table part
de zéro et met à jour chaque état exactement ; le réseau part d'un tirage
aléatoire par seed et généralise — chaque seed sculpte des frontières de
décision légèrement différentes, et les états de départ peu visités peuvent
rester mal résolus. Le temps d'entraînement variable (± 16 s) suit la même
logique : trajectoires d'apprentissage différentes → épisodes plus ou moins
longs → budget de calcul différent.

**Décision.** Aucun « correctif » appliqué : chaque variante candidate a été
mesurée avant/après et aucune n'améliore le défaut actuel. La variance
résiduelle (± 0,5 de reward, 2 états sur 300) est le prix structurel de
l'approximation neuronale sur un problème que la tabulation résout exactement —
et elle n'est mesurable que grâce à l'évaluation exhaustive.

## 7. Bonus : Swimmer (MuJoCo, contrôle continu)

Le sujet propose en bonus de remplacer Taxi par un jeu d'arcade. Nous avons
fait un choix plus ambitieux, assumé comme tel : **Swimmer-v5** (MuJoCo), du
contrôle **continu** (observations ℝ⁸, actions ℝ² — couples articulaires), là
où l'arcade reste en actions discrètes. Ce choix prolonge directement le
questionnement du §6 : que devient le deep RL quand l'espace d'états n'est plus
énumérable du tout ?

Deux agents, mêmes standards (seeds, checkpoints, vidéos, dashboard) :

| Agent | Principe | Reward final (test) | Constat |
|---|---|---|---|
| swimmer-dqn | DQN sur grille d'actions discrétisée (5² = 25 actions) | **−0,7** (pic à 38,5 à l'épisode 250, puis effondrement à 4,7) | La discrétisation + l'instabilité DQN ne survivent pas au contrôle continu |
| swimmer-td3 | TD3 (actor-critic continu : double critique clippé, lissage de la cible, updates retardés) | **361,0** — nage stable | Les mécanismes anti-surestimation deviennent indispensables ici |

La mise en regard est le vrai enseignement : sur Taxi, Double DQN n'apporte
rien (§6) ; sur Swimmer, les mêmes idées (double critique, cibles lissées) font
la différence entre un agent qui nage et un agent qui s'effondre. Le remède
dépend de la maladie — et la maladie dépend de l'environnement.

## 8. Architecture logicielle

```
src/taxi_driver/
  agents/      base.py (ABC : boucle test partagée, éval exhaustive)
               tabular.py (Q-table + hook _end_episode)
               montecarlo.py · sarsa.py · qlearning.py  (chacun ~1 méthode)
               dqn.py (PyTorch : embedding, replay, target net, leviers d'étude)
               random.py
  core/        config.py · metrics.py · stats.py (IC95) · plotting.py
               serialization.py (.npz, sans pickle) · defaults.py
  env/         wrapper.py (création seedée, énumération des 300 états, décodage)
  benchmark.py (multi-agents multi-seeds → results/timeseries/manifest/index)
  sweep.py     (un agent × grille d'hyperparamètres, produit cartésien)
  cli/         (train/test/benchmark/sweep, modes user et time-limited)
  dashboard/   (Streamlit : historique, run detail + heatmap exhaustive,
                compare, launch, sweep, swimmer)
```

Les agents tabulaires ne diffèrent que par leur règle de mise à jour (une
méthode chacun) ; Monte Carlo n'a nécessité qu'un hook de fin d'épisode. Toute
affirmation du rapport est adossée à un artefact versionné (`manifest.json`
avec sha git, seeds, argv) et régénérable en une commande.

## 9. Conclusion

Sur Taxi-v3, la hiérarchie mesurée est nette : les méthodes TD tabulaires
résolvent le problème exactement et instantanément (politique optimale
identique sur tous les seeds, 3 s) ; Monte Carlo paie sa variance de cibles
(99,5 %, convergence plus lente) ; le DQN atteint quasiment l'optimal mais 30×
plus lentement et avec une variance structurelle d'initialisation — mesurable
uniquement grâce à une évaluation exhaustive et un protocole de seeds
rigoureux. Le bonus Swimmer inverse la perspective : quand l'espace d'états
devient continu, la tabulation disparaît et les raffinements du deep RL (TD3)
cessent d'être du luxe pour devenir la condition d'existence de la solution.
