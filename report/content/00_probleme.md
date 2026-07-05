# 1. Le problème

> Tous les chiffres de ce rapport proviennent de runs tracés : le benchmark officiel `2026-07-03_official_v2` (5 agents × 5 seeds × 10 000 épisodes, évaluation exhaustive) et cinq sweeps. Chaque run est rejouable via la CLI (commande, sha git et seeds archivés dans son `manifest.json`).

**Taxi-v3** (Gymnasium) : un taxi navigue dans une grille 5×5 pour prendre un passager à l'un de 4 dépôts et le déposer à sa destination.

| Propriété | Valeur |
|---|---|
| Espace d'états | 500 — dont **300 départs valides** (25 × 4 × 3) |
| Espace d'actions | 6 (sud, nord, est, ouest, prendre, déposer) |
| Récompenses | +20 dépôt · −1 par pas · −10 action illégale |
| Dynamique | Déterministe, troncature à 200 pas |

Le problème n'est pas résolvable par hasard : notre baseline aléatoire livre le passager dans seulement **5,1 %** des épisodes (en errant assez longtemps), avec un reward moyen de **−771,6**. Tout l'enjeu est d'apprendre une politique qui livre en ~13 pas — l'optimal moyen.
