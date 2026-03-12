# Agent aléatoire (Random Baseline)

## Rôle

L'agent aléatoire sert de **baseline** : il choisit une action au hasard à chaque pas de temps, sans aucun apprentissage. Son unique objectif est de fournir un point de comparaison pour évaluer les performances des autres algorithmes.

## Fonctionnement

A chaque étape, l'agent sélectionne uniformément une action parmi les 6 actions possibles (se déplacer dans les 4 directions, prendre un passager, déposer un passager). Il ne mémorise rien et ne s'améliore jamais.

## Pourquoi c'est utile

- **Référence minimale** : tout agent qui apprend devrait faire mieux qu'un agent aléatoire. Si ce n'est pas le cas, l'algorithme ou ses hyperparamètres sont probablement mal configurés.
- **Borne inférieure** : les récompenses moyennes de l'agent aléatoire établissent le plancher de performance sur l'environnement Taxi-v3.
- **Validation du pipeline** : exécuter l'agent aléatoire permet de vérifier que l'environnement, les métriques et les visualisations fonctionnent correctement avant de lancer des entraînements plus longs.

## Performances attendues

Sur Taxi-v3, l'agent aléatoire obtient typiquement une récompense moyenne très négative (autour de -200) et un taux de succès proche de 0%, car il est extrêmement improbable de résoudre le problème par hasard dans la limite de 200 pas.
