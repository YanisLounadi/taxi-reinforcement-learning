# Taxi Driver - Reinforcement Learning sur Taxi-v3

Projet d'apprentissage par renforcement sur l'environnement [Gymnasium Taxi-v3](https://gymnasium.farama.org/environments/toy_text/taxi/). Quatre algorithmes sont implementes et compares : **brute-force (random)**, **Q-Learning**, **SARSA** et **DQN**.

L'infrastructure partagee permet a chaque membre de l'equipe de travailler sur son algorithme de maniere independante, tout en utilisant le meme pipeline d'entrainement, de test, de metriques et de sauvegarde.

## Prerequis

- [uv](https://docs.astral.sh/uv/getting-started/installation/) installe (gere Python 3.12 automatiquement)

## Setup

```bash
git clone <repo-url>
cd T-AIA-902-PAR_13

# Installe Python 3.12, les deps et le projet en mode editable
uv sync

# Installe les hooks pre-commit (ruff lint + format)
uv run pre-commit install
```

## Utilisation

```bash
# Entrainer et tester l'agent brute-force (baseline)
uv run taxi-driver random -n 1000 -t 10

# Avec seed specifique pour reproductibilite
uv run taxi-driver random -n 1000 -t 10 --seed 42

# Mode temps limite (s'arrete apres 30 secondes)
uv run taxi-driver random -n 100000 -t 10 --mode time-limited --time-limit 30

# Charger un modele sauvegarde (skip l'entrainement)
uv run taxi-driver random --load models/random_seed42.npz -t 10
```

### Options CLI

| Option | Description | Default |
|--------|-------------|---------|
| `algorithm` | Algorithme a utiliser (`random`, `qlearning`, `sarsa`, `dqn`) | requis |
| `-n`, `--train-episodes` | Nombre d'episodes d'entrainement | 10000 |
| `-t`, `--test-episodes` | Nombre d'episodes de test | 10 |
| `--mode` | `user` (replay visuel) ou `time-limited` | `user` |
| `--seed` | Seed pour reproductibilite | 42 |
| `--time-limit` | Limite de temps en secondes (mode time-limited) | 60.0 |
| `--load` | Chemin vers un modele sauvegarde | - |

## Qualite du code

```bash
# Lancer les tests
uv run pytest

# Linter
uv run ruff check src/ tests/

# Formatter
uv run ruff format src/ tests/
```

Les hooks pre-commit lancent automatiquement ruff (lint + format) avant chaque commit. Un commit avec des erreurs de lint sera bloque.

## Ajouter un nouvel algorithme

1. Creer `src/taxi_driver/agents/<nom>.py` :

```python
from pathlib import Path
from taxi_driver.agents.base import BaseAgent
from taxi_driver.core.config import AgentConfig
from taxi_driver.core.metrics import TrainResult, TestResult

class MonAgent(BaseAgent, name="mon-algo"):
    def __init__(self, env, config: AgentConfig) -> None:
        super().__init__(env, config)
        # Initialiser l'etat appris (Q-table, reseau, etc.)

    def get_action(self, state: int) -> int: ...
    def train(self, episodes: int) -> TrainResult: ...
    def test(self, episodes: int) -> TestResult: ...
    def save(self, path: Path) -> None: ...
    def load(self, path: Path) -> None: ...
```

2. Enregistrer l'import dans `src/taxi_driver/agents/__init__.py` :

```python
from taxi_driver.agents import mon_algo  # noqa: F401
```

3. Verifier :

```bash
uv run taxi-driver mon-algo -n 1000 -t 10
uv run pytest
```

L'agent brute-force (`src/taxi_driver/agents/random.py`) sert d'implementation de reference.

## Structure du projet

```
src/taxi_driver/
├── cli/
│   ├── __init__.py        # Point d'entree main() + argparse
│   └── display.py         # Replay d'episodes en mode user (ANSI)
├── agents/
│   ├── base.py            # BaseAgent ABC + registre automatique
│   └── random.py          # Agent brute-force (baseline)
├── core/
│   ├── config.py          # AgentConfig (seed, hyperparams)
│   ├── metrics.py         # TrainResult, TestResult, MetricsCollector
│   ├── serialization.py   # Sauvegarde/chargement de modeles (.npz)
│   └── plotting.py        # Graphiques (progression, benchmark)
└── env/
    └── wrapper.py         # Factory pour l'environnement Taxi-v3

tests/                     # Tests unitaires et smoke tests CLI
models/                    # Modeles sauvegardes (gitignore)
plots/                     # Graphiques generes (gitignore)
```

## Workflow de developpement

1. Creer une branche depuis `main`
2. Implementer l'algorithme dans `src/taxi_driver/agents/`
3. Ecrire les tests dans `tests/`
4. `uv run pytest` pour valider
5. Commit (les hooks pre-commit verifient le lint automatiquement)
6. Ouvrir une PR
