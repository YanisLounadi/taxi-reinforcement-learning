# Taxi Driver — Reinforcement Learning sur Taxi-v3

Projet d'apprentissage par renforcement sur l'environnement [Gymnasium Taxi-v3](https://gymnasium.farama.org/environments/toy_text/taxi/). Cinq algorithmes sont implementes et compares : **brute-force (random)**, **Monte Carlo**, **SARSA**, **Q-Learning** et **DQN**.

L'infrastructure partagee permet a chaque membre de l'equipe de travailler sur son algorithme de maniere independante, tout en utilisant le meme pipeline d'entrainement, de test, de metriques et de sauvegarde. Un mode benchmark compare les agents sur plusieurs seeds, et un dashboard Streamlit visualise les resultats.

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

### Entrainer et tester un agent

```bash
# Entrainer et tester l'agent brute-force (baseline)
uv run taxi-driver random -n 1000 -t 10

# Q-Learning avec seed specifique pour reproductibilite
uv run taxi-driver qlearning -n 10000 -t 100 --seed 42

# Mode temps limite (s'arrete apres 30 secondes)
uv run taxi-driver dqn -n 100000 -t 10 --mode time-limited --time-limit 30

# Charger un modele sauvegarde (skip l'entrainement)
uv run taxi-driver qlearning --load models/qlearning_seed42.npz -t 10

# Surcharger des hyperparametres
uv run taxi-driver qlearning -n 10000 --alpha 0.2 --gamma 0.99 --epsilon-decay 0.999
```

A la fin d'un run, le modele est sauvegarde dans `models/`, un graphique de progression dans `plots/`, et (en mode `user`) un episode de test est rejoue en ANSI dans le terminal.

#### Options CLI

| Option | Description | Default |
|--------|-------------|---------|
| `algorithm` | Algorithme a utiliser (`random`, `montecarlo`, `sarsa`, `qlearning`, `dqn`) | requis |
| `-n`, `--train-episodes` | Nombre d'episodes d'entrainement | 10000 |
| `-t`, `--test-episodes` | Nombre d'episodes de test (mode `sampled`) | 10 |
| `--mode` | `user` (replay visuel) ou `time-limited` | `user` |
| `--seed` | Seed d'entrainement (env, action space, numpy, torch) | 42 |
| `--eval-seed` | Seed de la phase d'evaluation, decouple de l'entrainement | seed + 10000 |
| `--eval-mode` | `sampled` (episodes tires au sort) ou `exhaustive` (les 300 etats initiaux valides, une fois chacun) | `sampled` |
| `--time-limit` | Limite de temps en secondes (mode time-limited) | 60.0 |
| `--load` | Chemin vers un modele sauvegarde | - |

#### Hyperparametres (optionnels)

Toute valeur omise utilise la valeur par defaut de l'agent.

| Option | Description | Agents concernes |
|--------|-------------|------------------|
| `--alpha` | Taux d'apprentissage | montecarlo, sarsa, qlearning |
| `--gamma` | Facteur d'actualisation | montecarlo, sarsa, qlearning, dqn |
| `--epsilon` | Epsilon initial | montecarlo, sarsa, qlearning, dqn |
| `--epsilon-min` | Epsilon minimal | montecarlo, sarsa, qlearning, dqn |
| `--epsilon-decay` | Taux de decroissance d'epsilon | montecarlo, sarsa, qlearning, dqn |
| `--lr` | Taux d'apprentissage du reseau | dqn |
| `--batch-size` | Taille de batch | dqn |
| `--replay-buffer-size` | Taille du replay buffer | dqn |
| `--target-update-freq` | Frequence de mise a jour du target net | dqn |
| `--hidden-sizes` | Tailles des couches cachees (ex: `--hidden-sizes 128 128`) | dqn |

### Benchmark comparatif

Compare plusieurs agents sur plusieurs seeds et ecrit les resultats dans `benchmark_output/` (consultables ensuite dans le dashboard).

```bash
# Benchmark complet (tous les agents, seeds par defaut)
uv run taxi-driver benchmark

# Cibler des agents et des seeds specifiques
uv run taxi-driver benchmark --agents qlearning sarsa --seeds 42 123 456

# Surcharger des hyperparametres par agent (JSON)
uv run taxi-driver benchmark --hp-json '{"dqn":{"lr":0.001},"qlearning":{"alpha":0.2}}'
```

| Option | Description | Default |
|--------|-------------|---------|
| `--agents` | Agents a comparer | `random montecarlo sarsa qlearning dqn` |
| `--seeds` | Seeds a utiliser | `42 123 456 789 1337` |
| `--train-episodes` | Episodes d'entrainement par run | 10000 |
| `--test-episodes` | Episodes de test par run (mode `sampled`) | 100 |
| `--eval-mode` | `sampled` ou `exhaustive` (300 etats initiaux) | `sampled` |
| `--output-dir` | Repertoire de sortie | `benchmark_output/` |
| `--run-name` | Nom du run (defaut : `{date}_{git_sha}`) | - |
| `--hp-json` | Surcharges d'hyperparams par agent, en JSON | - |

Les agregats inter-seeds (`results.json`) exposent `mean`, `std` (ecart-type d'echantillon, ddof=1), `sem` et `ci95` (demi-largeur de l'intervalle de confiance a 95 %, t de Student). Le taux de succes compte les livraisons effectives (flag `terminated`), pas le signe du reward.

### Sweep d'hyperparametres (un seul agent)

Benchmark un seul algorithme en faisant varier un ou plusieurs hyperparametres (produit cartesien), avec le meme protocole que le benchmark (N seeds par config, seed d'evaluation decouple).

```bash
# Balayer alpha pour Q-Learning
uv run taxi-driver sweep --agent qlearning --param alpha=0.05,0.1,0.3,0.5

# Grille 2D pour DQN, evaluation exhaustive
uv run taxi-driver sweep --agent dqn --param lr=0.0005,0.001,0.005 \
    --param target_update_freq=20,100,500 --eval-mode exhaustive
```

| Option | Description | Default |
|--------|-------------|---------|
| `--agent` | Agent a balayer | requis |
| `--param` | `nom=v1,v2,...` — repetable pour une grille multi-parametres | requis |
| `--seeds` | Seeds par config | `42 123 456` |
| `--train-episodes` / `--test-episodes` / `--eval-mode` / `--output-dir` / `--run-name` | identiques au benchmark | - |

Sorties dans `benchmark_output/runs/<id>/` : `sweep.json` (agregats mean/IC95 par config), `plots/sweep_convergence.png` (convergences superposees) et, pour un sweep a 1 parametre, `plots/sweep_<param>_kpis.png` (KPIs vs valeur du parametre).

### Dashboard Streamlit

Interface web pour explorer l'historique des benchmarks, comparer les agents, rejouer un agent entraine et lancer de nouveaux runs.

```bash
# Installer les deps du dashboard (streamlit, plotly, pandas)
uv sync --extra dashboard

# Lancer l'interface (http://localhost:8501)
uv run streamlit run src/taxi_driver/dashboard/app.py
```

Pages disponibles dans la sidebar :

- **Home** — historique des runs et tendances
- **Run detail** — detail d'un run + replay live d'un agent entraine
- **Compare** — comparaison d'agents entre runs
- **Launch** — lancer un benchmark depuis l'UI
- **Swimmer** — runs du bonus Swimmer : lecteur video des checkpoints + courbes (lit `swimmer_output/`)

Le dashboard lit les runs depuis `benchmark_output/`. Pour pointer vers un autre repertoire, definir la variable d'environnement `TAXI_DRIVER_OUTPUT_DIR`.

## Bonus — Swimmer (MuJoCo, deep RL continu)

Partie bonus independante : entrainer un agent sur l'environnement [MuJoCo Swimmer-v5](https://gymnasium.farama.org/environments/mujoco/swimmer/) et **visualiser sa progression** par des videos capturees a des moments cles de l'entrainement.

Swimmer a un espace d'actions **continu** (`Box(-1, 1, (2,))`), incompatible avec le DQN classique. Deux agents sont fournis (code maison PyTorch, dans `src/swimmer/`) :

- **`swimmer-dqn`** — deep Q-learning sur une grille d'actions **discretisee** (`K` paliers par torque -> `K²` actions). Fidele a la logique Q-learning du projet Taxi.
- **`swimmer-td3`** — TD3 (actor-critic continu), point de comparaison pour un meilleur resultat de nage.

### Setup

```bash
# Installe gymnasium[mujoco] + imageio (capture video). mujoco est self-contained.
uv sync --extra swimmer
```

### Entrainement

```bash
# DQN discretise, 1000 episodes, grille 5x5, avec captures video
uv run swimmer-driver dqn -n 1000 --bins 5 --seed 42

# TD3 (actions continues) pour comparaison
uv run swimmer-driver td3 -n 1000 --seed 42

# Run rapide pour tester la chaine (episodes courts, sans video)
uv run swimmer-driver dqn -n 20 --max-steps 100 --no-video

# Choisir les instants de capture (fractions de l'entrainement)
uv run swimmer-driver dqn -n 1000 --checkpoints 0 0.1 0.25 0.5 1.0
```

| Option | Description | Default |
|--------|-------------|---------|
| `agent` | `dqn` (discretise) ou `td3` (continu) | requis |
| `-n`, `--episodes` | Episodes d'entrainement | 1000 |
| `--bins` | Paliers par dimension de torque (DQN) | 5 |
| `--seed` | Seed | 42 |
| `--checkpoints` | Fractions d'entrainement a filmer | `0 0.1 0.25 0.5 0.75 1.0` |
| `--no-video` | Desactive la capture video | - |
| `--max-steps` | Plafond de pas par episode | 1000 |
| `--output-dir` | Repertoire de sortie | `swimmer_output/` |

Hyperparametres optionnels : `--lr`, `--gamma`, `--batch-size`, `--hidden-sizes`, `--epsilon-decay` (DQN), `--tau` / `--start-steps` (TD3).

### Sorties (effet « waw »)

Chaque run ecrit dans `swimmer_output/runs/<run_id>/` :

```text
videos/
├── checkpoint_ep000000.mp4   # politique aleatoire (avant entrainement)
├── checkpoint_ep000500.mp4   # mi-parcours
├── checkpoint_ep001000.mp4   # politique finale
└── progression.mp4           # montage : evolution de l'agent en une video
models/                       # poids sauvegardes a chaque checkpoint + final
plots/
├── training.png              # courbe d'apprentissage (return + loss)
└── checkpoint_returns.png    # return greedy a chaque instant filme
manifest.json                 # meta + KPIs (test_mean_reward, ...)
timeseries.json               # return / steps / loss / epsilon par episode
checkpoints.json              # index {episode, return, video, model}
```

La video `progression.mp4` montre l'agent passer du gigotage aleatoire a une nage coordonnee — c'est le livrable phare.

### Visualisation dans le dashboard

La page **Swimmer** du dashboard (`uv sync --extra dashboard --extra swimmer` puis lancer Streamlit) permet de scruber les videos de checkpoints et de comparer la courbe d'apprentissage cote a cote. Elle lit `swimmer_output/` (override : variable `SWIMMER_OUTPUT_DIR`).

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

L'agent brute-force (`src/taxi_driver/agents/random.py`) sert d'implementation de reference. Les agents tabulaires (Q-Learning, SARSA) partagent la logique commune de `agents/tabular.py`.

## Structure du projet

```text
src/taxi_driver/
├── cli/
│   ├── __init__.py        # Point d'entree main() + argparse (run & benchmark)
│   ├── __main__.py        # python -m taxi_driver.cli
│   └── display.py         # Replay d'episodes en mode user (ANSI)
├── agents/
│   ├── base.py            # BaseAgent ABC + registre automatique
│   ├── random.py          # Agent brute-force (baseline)
│   ├── tabular.py         # Base commune Q-Learning / SARSA
│   ├── qlearning.py       # Q-Learning
│   ├── sarsa.py           # SARSA
│   └── dqn.py             # Deep Q-Network (PyTorch)
├── core/
│   ├── config.py          # AgentConfig (seed, hyperparams)
│   ├── defaults.py        # Defaults partages CLI / dashboard
│   ├── callbacks.py       # Hooks par episode (progression)
│   ├── metrics.py         # TrainResult, TestResult, MetricsCollector
│   ├── serialization.py   # Sauvegarde/chargement de modeles (.npz)
│   └── plotting.py        # Graphiques (progression, benchmark)
├── dashboard/
│   ├── app.py             # Landing page Streamlit (historique)
│   ├── data.py            # Lecture des runs (benchmark_output/)
│   ├── charts.py          # Graphiques Plotly
│   ├── play.py            # Replay live d'un agent
│   └── pages/             # Run detail, Compare, Launch
├── env/
│   └── wrapper.py         # Factory pour l'environnement Taxi-v3
└── benchmark.py           # Pipeline de benchmark multi-agents / multi-seeds

src/swimmer/               # Bonus : deep RL sur MuJoCo Swimmer-v5
├── env.py                 # Factory Swimmer + wrapper de discretisation d'action
├── networks.py            # MLP Q-network, Actor, Critic (PyTorch)
├── replay.py              # Replay buffer continu
├── agents/
│   ├── dqn.py             # DQN sur actions discretisees
│   └── td3.py             # TD3 (actor-critic continu)
├── video.py               # Capture video des checkpoints (effet waw)
├── train.py               # Pipeline d'entrainement + checkpoints + artifacts
└── cli.py                 # Entree swimmer-driver

tests/                     # Tests unitaires et smoke tests CLI
models/                    # Modeles sauvegardes (gitignore)
plots/                     # Graphiques generes (gitignore)
benchmark_output/          # Resultats de benchmark + index (gitignore)
swimmer_output/            # Runs Swimmer : videos, modeles, plots (gitignore)
```

## Workflow de developpement

1. Creer une branche depuis `main`
2. Implementer l'algorithme dans `src/taxi_driver/agents/`
3. Ecrire les tests dans `tests/`
4. `uv run pytest` pour valider
5. Commit (les hooks pre-commit verifient le lint automatiquement)
6. Ouvrir une PR
