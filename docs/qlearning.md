# Q-Learning

## Principe

Q-Learning est un algorithme d'apprentissage par renforcement **off-policy** : il apprend la valeur de la politique optimale indépendamment de la politique suivie pendant l'exploration.

## Comment il apprend

A chaque transition, l'agent met à jour sa table Q en utilisant la **meilleure action possible** dans l'état suivant, même si ce n'est pas l'action qu'il va réellement exécuter. La règle de mise à jour utilise le maximum des valeurs Q de l'état suivant.

## Différence avec SARSA

La distinction fondamentale est dans la cible de mise à jour :
- **SARSA** utilise la valeur Q de l'action **réellement choisie** dans l'état suivant (incluant l'exploration)
- **Q-Learning** utilise la valeur Q de la **meilleure action** dans l'état suivant (politique optimale)

Cette différence a des conséquences pratiques : Q-Learning converge vers la politique optimale quelle que soit la stratégie d'exploration, tandis que SARSA converge vers une politique qui tient compte du risque lié à l'exploration.

## Caractéristique off-policy

En découplant la politique d'exploration (comment l'agent agit) de la politique apprise (ce que l'agent mémorise comme optimal), Q-Learning peut explorer agressivement tout en apprenant la politique idéale. Cela le rend souvent plus rapide à converger vers la solution optimale.

## Quand utiliser Q-Learning

- Quand on cherche la politique optimale sans se soucier du comportement pendant l'entraînement
- Pour des environnements discrets avec un espace d'états et d'actions de taille raisonnable
- Quand on veut maximiser la performance finale plutôt que la sécurité de l'exploration

## Performances sur Taxi-v3

Q-Learning atteint typiquement de très bonnes performances après quelques milliers d'épisodes, avec des récompenses moyennes positives et un taux de succès élevé. Il est généralement légèrement plus performant que SARSA sur cet environnement car les pénalités d'exploration sont limitées.
