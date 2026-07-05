# 7. Bonus : Swimmer (MuJoCo, contrôle continu)

Le sujet propose en bonus de remplacer Taxi par un jeu d'arcade. Nous avons fait un choix plus ambitieux, assumé comme tel : **Swimmer-v5** (MuJoCo), du contrôle **continu** (observations ℝ⁸, actions ℝ² — couples articulaires), là où l'arcade reste en actions discrètes. Ce choix prolonge directement le questionnement du §6 : que devient le deep RL quand l'espace d'états n'est plus énumérable du tout ?

Deux agents, mêmes standards (seeds, checkpoints, vidéos de progression, page dashboard dédiée) :

| Agent | Principe | Reward test | Constat |
|---|---|---|---|
| swimmer-dqn | DQN, actions discrétisées (5² = 25) | **−0,7** (pic 38,5 → effondrement) | Ne survit pas au continu |
| swimmer-td3 | TD3 (actor-critic continu) | **361,0** — nage stable | Anti-surestimation indispensable |

Le TD3 combine double critique clippé, lissage de la cible et mises à jour retardées de l'acteur ; le DQN discrétisé culmine à 38,5 vers l'épisode 250 puis s'effondre à 4,7 en fin d'entraînement.

La mise en regard est le vrai enseignement : sur Taxi, Double DQN n'apporte rien (§6) ; sur Swimmer, les mêmes idées (double critique, cibles lissées) font la différence entre un agent qui nage et un agent qui s'effondre. Le remède dépend de la maladie — et la maladie dépend de l'environnement.
