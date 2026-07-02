# Script de démonstration (~5 min)

> Préparation : `uv run streamlit run src/taxi_driver/dashboard/app.py`, onglet
> déjà ouvert sur la page d'accueil. Runs requis : `2026-07-03_official_v2`
> (benchmark officiel) et `sweep_qlearning_epsdecay`. Vidéos Swimmer dans
> `swimmer_output/runs/td3_demo/`.

## 1. Accueil — 30 s

- Historique des runs, sparklines par agent. Message : « chaque chiffre de la
  soutenance sort d'un de ces runs, versionné avec son sha git et ses seeds ».

## 2. Run detail (`2026-07-03_official_v2`) — 90 s

- KPIs headline : random −771 vs tabulaires ~7,9.
- Courbe de convergence (ruban = IC95 sur 5 seeds) : Monte Carlo plus lent que
  SARSA/Q-Learning, DQN entre les deux.
- **Play live** : lancer un épisode Q-Learning → livraison en ~13 pas.
  Phrase-clé : « politique greedy, aucune chance impliquée : même seed, même
  épisode ».

## 3. Évaluation exhaustive — 60 s (le différenciant)

- Section « Exhaustive evaluation » : sélectionner `qlearning` → heatmap toute
  verte, 300/300. Puis `dqn` → pointer les **2 états en échec** (états 6 et
  471, 80 % de succès).
- Phrase-clé : « on ne teste pas un échantillon, on teste TOUT l'espace des
  départs — c'est comme ça qu'on a localisé la variance du DQN à 2 états
  près ».

## 4. Sweep — 60 s

- Page Sweep, run `sweep_qlearning_epsdecay` : courbe KPI vs paramètre + table.
- Montrer la convergence : decay 0,999 rapide, 0,9999 « ne converge jamais »
  en train **mais** 100 % au test dans la table.
- Phrase-clé : « nos hyperparamètres sont choisis par la mesure, pas à
  l'intuition — et voici le piège train/test qu'on aurait pris sans séparer
  les KPIs ».

## 5. Swimmer — 60 s (le final)

- Page Swimmer, run `td3_demo` : vidéo de progression 0 % → 100 % (le moment
  « waw »), puis courbe de reward.
- Basculer sur `dqn_demo` : effondrement du DQN discrétisé (pic 38,5 →
  final 4,7).
- Phrase-clé : « sur Taxi, Double DQN ne sert à rien ; sur du continu, les
  mêmes idées font la différence entre nager et couler ».

## Plans B

| Étape | Si ça casse |
|---|---|
| Dashboard ne démarre pas | `uv run taxi-driver qlearning --load models/qlearning_seed42.npz -t 3 --eval-mode exhaustive` en terminal : replay ANSI + 300/300 |
| Play live lent/figé | captures d'écran préparées dans le PPTX (dupliquer chaque écran de démo en slide de secours) |
| Vidéos Swimmer absentes | `swimmer_output/runs/td3_demo/videos/progression.mp4` copié en local avant la soutenance |

## Checklist avant soutenance

- [ ] `uv run pytest` vert, `benchmark_output/` ne contient que les runs officiels
- [ ] Dashboard lancé, les 5 pages ouvertes une fois (warm-up)
- [ ] Répétition chronométrée ≤ 5 min effectuée
- [ ] Captures de secours intégrées au PPTX
