# Taxi Driver Lab

Projet local pour resoudre Taxi-v3 avec des algorithmes episodiques model-free, comparer les performances et lancer des tests parametrables via une interface web Flask.

Le sujet source est [project-2.pdf](project-2.pdf).

## Contenu

- `taxi_driver/env.py`: adaptateur Gymnasium Taxi-v3 avec fallback local compatible Taxi-v3.
- `taxi_driver/agents.py`: random bruteforce, Q-Learning, Deep Q-Learning, SARSA.
- `taxi_driver/benchmark.py`: entrainement, evaluation, traces d'episodes, profils de comparaison.
- `taxi_driver/app.py`: API Flask.
- `taxi_driver/templates/index.html` et `taxi_driver/static/*`: interface web locale.
- `tests/`: tests automatises.
- `scripts/run_benchmark.py`: benchmark CLI en JSON.
- `scripts/generate_results.py`: regenere [RESULTS.md](RESULTS.md).

## Installation

```bash
cd <dossier-du-projet>
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`gymnasium[toy-text]` est liste dans les dependances. Si Gymnasium n'est pas installe, l'application et les tests utilisent le fallback local Taxi-v3.

## Lancer l'app web

```bash
source .venv/bin/activate
python run.py
```

Ouvrir ensuite [http://127.0.0.1:5000](http://127.0.0.1:5000).

Si le port 5000 est deja utilise:

```bash
PORT=5001 python run.py
```

Modes disponibles:

- `Comparatif`: lance random bruteforce, premier Q-Learning, Q-Learning optimise, Deep Q-Learning et SARSA.
- `Utilisateur`: lance un seul algorithme avec les hyperparametres saisis.
- `Temps limite`: entraine le profil selectionne jusqu'a la limite en secondes.

Champs modifiables dans l'UI:

- episodes de training et de test
- `max_steps`
- seed
- algorithme
- learning rate
- gamma
- epsilon, epsilon min, epsilon decay
- hyperparametres DQN: hidden size, batch size, replay capacity, target update, warmup steps, train every, gradient clip
- reward shaping de distance
- limite de temps

## Lancer les tests

```bash
python3 -m pytest -q
```

Etat actuel:

```text
13 passed
```

## Benchmarks CLI

Lancer les profils par defaut:

```bash
python3 scripts/run_benchmark.py
```

Changer les volumes de test:

```bash
python3 scripts/run_benchmark.py \
  --training-episodes 3000 \
  --evaluation-episodes 200 \
  --max-steps 200 \
  --seed 11 \
  --output benchmark.json
```

Forcer le fallback local au lieu de Gymnasium:

```bash
python3 scripts/run_benchmark.py --prefer-local-env
```

Regenerer le fichier de resultats:

```bash
python3 scripts/generate_results.py
```

## Customiser les profils

Les profils de comparaison sont dans [taxi_driver/benchmark.py](taxi_driver/benchmark.py), variable `DEFAULT_PROFILES`.

Chaque profil accepte:

- `name`
- `algorithm`: `random`, `q_learning`, `deep_q_learning`, `sarsa`
- `training_episodes`
- `evaluation_episodes`
- `max_steps`
- `seed`
- `learning_rate`
- `discount_factor`
- `epsilon`
- `epsilon_min`
- `epsilon_decay`
- `optimistic_init`
- `hidden_size`
- `batch_size`
- `replay_capacity`
- `target_update_interval`
- `warmup_steps`
- `train_every`
- `gradient_clip`
- `shaping_distance_weight`
- `time_limit_seconds`
- `prefer_gymnasium`

Exemple API:

```bash
curl -X POST http://127.0.0.1:5000/api/benchmark \
  -H "Content-Type: application/json" \
  -d '{
    "mode": "custom",
    "compare": false,
    "config": {
      "name": "my_deep_q_learning",
      "algorithm": "deep_q_learning",
      "training_episodes": 4500,
      "evaluation_episodes": 100,
      "max_steps": 200,
      "learning_rate": 0.015,
      "discount_factor": 0.98,
      "epsilon": 1.0,
      "epsilon_min": 0.03,
      "epsilon_decay": 0.9975,
      "hidden_size": 96,
      "batch_size": 64,
      "replay_capacity": 20000,
      "target_update_interval": 300,
      "warmup_steps": 300,
      "train_every": 4,
      "gradient_clip": 4.0,
      "shaping_distance_weight": 0.25
    }
  }'
```

## Resultats

Le dernier comparatif mesure:

- random bruteforce: 198.27 steps moyens, 3.0% de succes
- premier Q-Learning: 111.16 steps moyens, 47.0% de succes
- Q-Learning optimise: 13.00 steps moyens, 100.0% de succes
- Deep Q-Learning: 17.20 steps moyens, 99.0% de succes
- SARSA: 13.48 steps moyens, 100.0% de succes

Voir [RESULTS.md](RESULTS.md) pour le tableau complet et la strategie d'optimisation.
