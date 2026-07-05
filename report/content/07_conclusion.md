# 8. Architecture et conclusion

## 8.1. Architecture logicielle

Le code impose la comparabilité : `BaseAgent` porte la boucle d'évaluation partagée (dont le mode exhaustif) ; les agents tabulaires ne diffèrent que par leur règle de mise à jour (une méthode chacun — Monte Carlo n'a nécessité qu'un hook de fin d'épisode) ; `benchmark.py` et `sweep.py` orchestrent les runs multi-seeds et sérialisent chaque artefact (`results.json`, `timeseries.json`, `manifest.json` avec sha git, seeds et argv) ; un dashboard Streamlit (historique, détail de run avec heatmap exhaustive et replay live, comparaison, sweeps, Swimmer) sert d'interface graphique. Toute affirmation de ce rapport est adossée à un artefact versionné et régénérable en une commande.

## 8.2. Conclusion

Sur Taxi-v3, la hiérarchie mesurée est nette : les méthodes TD tabulaires résolvent le problème exactement et instantanément (politique optimale identique sur tous les seeds, 3 s) ; Monte Carlo paie sa variance de cibles (99,5 %, convergence plus lente) ; le DQN atteint quasiment l'optimal mais 30× plus lentement et avec une variance structurelle d'initialisation — mesurable uniquement grâce à une évaluation exhaustive et un protocole de seeds rigoureux. Le bonus Swimmer inverse la perspective : quand l'espace d'états devient continu, la tabulation disparaît et les raffinements du deep RL (TD3) cessent d'être du luxe pour devenir la condition d'existence de la solution.
