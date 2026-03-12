# SARSA

## Principe

SARSA (State-Action-Reward-State-Action) est un algorithme d'apprentissage par renforcement **on-policy** : il apprend la valeur de la politique qu'il suit réellement, y compris les actions exploratoires.

## Comment il apprend

A chaque transition, l'agent observe l'état actuel, l'action choisie, la récompense reçue, l'état suivant et l'action suivante (d'où le nom S-A-R-S-A). Il met à jour sa table de valeurs Q en se basant sur l'action qu'il va **réellement** exécuter ensuite, pas sur l'action optimale théorique.

## Exploration vs exploitation

L'agent utilise une stratégie epsilon-greedy : avec une probabilité epsilon il explore (action aléatoire), sinon il exploite (meilleure action connue). Epsilon décroît progressivement au fil des épisodes pour passer de l'exploration à l'exploitation.

## Caractéristique on-policy

Puisque SARSA évalue la politique qu'il suit (incluant l'exploration), il tend à apprendre des politiques plus **prudentes**. Si une action risquée mène parfois à de bonnes récompenses mais que l'exploration aléatoire autour de cette zone est dangereuse, SARSA apprendra à éviter cette zone.

## Quand utiliser SARSA

- Quand la sécurité de l'exploration compte (on veut éviter les états catastrophiques pendant l'apprentissage)
- Quand on souhaite que la politique apprise reflète le comportement réel de l'agent pendant l'entraînement
- Pour des environnements discrets de taille modérée, où une table Q peut être stockée en mémoire

## Performances sur Taxi-v3

Après quelques milliers d'épisodes, SARSA atteint généralement des récompenses positives et un taux de succès élevé, bien qu'il puisse être légèrement plus conservateur que Q-Learning dans ses choix d'actions.
