# Deep Q-Network (DQN)

## Principe

Le DQN étend le Q-Learning en remplaçant la table Q par un **réseau de neurones**. Au lieu de stocker une valeur pour chaque paire (état, action) dans un tableau, un réseau apprend à approximer la fonction Q à partir d'une représentation de l'état.

## Pourquoi un réseau de neurones

Les méthodes tabulaires (SARSA, Q-Learning) nécessitent de stocker une entrée pour chaque état possible. Cela fonctionne bien pour Taxi-v3 (500 états), mais devient impossible pour des environnements avec des espaces d'états continus ou très grands (images, coordonnées continues, etc.). Le réseau de neurones permet de **généraliser** entre des états similaires.

## Mécanismes clés

### Replay Buffer (mémoire de replay)

L'agent stocke ses expériences passées (état, action, récompense, état suivant) dans un buffer circulaire. Lors de l'optimisation, il échantillonne aléatoirement un mini-batch de ces expériences. Cela apporte deux avantages :
- **Décorrélation des données** : les transitions consécutives sont très corrélées, ce qui déstabilise l'apprentissage. L'échantillonnage aléatoire casse cette corrélation.
- **Réutilisation des données** : chaque expérience peut être utilisée plusieurs fois, améliorant l'efficacité d'apprentissage.

### Target Network (réseau cible)

Un second réseau, copie périodique du réseau principal, est utilisé pour calculer les cibles de mise à jour. Sans ce mécanisme, le réseau essaierait d'atteindre des cibles qui bougent à chaque mise à jour, ce qui provoque des oscillations et de l'instabilité.

### Exploration epsilon-greedy

Comme pour les méthodes tabulaires, l'agent explore avec une probabilité epsilon qui décroît au cours de l'entraînement, passant progressivement de l'exploration à l'exploitation.

## Améliorations implémentées

### Sélection automatique du device

L'entraînement choisit automatiquement le device le plus adapté à la taille du réseau. Pour les petits réseaux (comme celui utilisé sur Taxi-v3 avec 500 états), le CPU est privilégié car le coût de transfert des données vers un GPU (MPS ou CUDA) dépasse largement le gain de calcul. Pour des réseaux plus grands, le GPU est utilisé automatiquement lorsqu'il est disponible.

### Fréquence d'optimisation

Au lieu d'optimiser le réseau à chaque pas de temps, l'optimisation n'est effectuée qu'une fois tous les N pas. Cela réduit le coût computationnel sans sacrifier la qualité de l'apprentissage, car les mises à jour trop fréquentes sur des données similaires apportent peu de gain.

### Gradient clipping

Les gradients sont bornés en norme avant chaque mise à jour des poids. Cela empêche les mises à jour trop brutales qui peuvent déstabiliser l'apprentissage, particulièrement en début d'entraînement quand les récompenses sont très variables.

### Suivi de la loss

La loss (erreur entre les valeurs Q prédites et les cibles) est suivie épisode par épisode. Sa décroissance indique que le réseau apprend effectivement à prédire les récompenses futures. Une loss qui remonte ou oscille fortement peut signaler un problème d'hyperparamètres.

## Performances sur Taxi-v3

Le DQN est plus lent à entraîner que les méthodes tabulaires sur cet environnement (le réseau de neurones est surdimensionné pour 500 états discrets), mais il démontre la capacité d'un réseau à apprendre une politique efficace. C'est un tremplin vers des environnements plus complexes où les méthodes tabulaires ne sont plus applicables.
