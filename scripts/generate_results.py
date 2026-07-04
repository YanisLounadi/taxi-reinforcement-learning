#!/usr/bin/env python3
"""Generate RESULTS.md from the default benchmark profiles."""

from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from taxi_driver.benchmark import DEFAULT_PROFILES, AgentRunConfig, run_comparison


RESULTS_PATH = Path("RESULTS.md")


def local_profile(profile: AgentRunConfig) -> AgentRunConfig:
    values = asdict(profile)
    values["prefer_gymnasium"] = False
    return AgentRunConfig(**values)


def markdown_table(payload) -> str:
    lines = [
        "| Run | Algo | Train episodes | Mean reward | Mean base reward | Mean steps | Success | Illegal actions |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in payload["results"]:
        evaluation = result["evaluation"]
        lines.append(
            "| {name} | {algorithm} | {trained} | {reward:.2f} | {base:.2f} | {steps:.2f} | {success:.1f}% | {illegal:.2f} |".format(
                name=result["name"],
                algorithm=result["algorithm"],
                trained=result["episodes_trained"],
                reward=evaluation["mean_reward"],
                base=evaluation["mean_base_reward"],
                steps=evaluation["mean_steps"],
                success=evaluation["success_rate"] * 100,
                illegal=evaluation["mean_illegal_actions"],
            )
        )
    return "\n".join(lines)


def best_result(payload):
    return sorted(
        payload["results"],
        key=lambda item: (-item["evaluation"]["success_rate"], item["evaluation"]["mean_steps"]),
    )[0]


def main():
    payload = run_comparison(local_profile(profile) for profile in DEFAULT_PROFILES)
    best = best_result(payload)
    content = f"""# Taxi Driver - Resultats de benchmark

Generation: {payload["generated_at"]}

Configuration commune: Taxi-v3, max_steps=200, seed=7, evaluation sur 100 episodes.
Les rewards de test utilisent la definition standard Taxi-v3. Le reward shaping est applique uniquement pendant l'entrainement.

{markdown_table(payload)}

## Lecture rapide

Le meilleur run de cette execution est `{best["name"]}` avec {best["evaluation"]["mean_steps"]:.2f} steps moyens, {best["evaluation"]["mean_base_reward"]:.2f} de reward moyen standard et {best["evaluation"]["success_rate"] * 100:.1f}% de succes.

Le baseline `random_bruteforce` sert de point de comparaison naif: il explore les actions uniformement et n'apprend pas de politique.
`q_learning_first_try` represente le premier modele non optimise, sans reward shaping et avec une exploration plus simple.
`q_learning_optimized` augmente le discount factor, garde plus longtemps l'exploration utile, puis exploite une Q-table apprise avec shaping de distance.
`deep_q_learning` utilise un reseau MLP, un replay buffer et un target network pour approximer Q(s, a).
`sarsa_comparison` ajoute un comparatif on-policy.

## Strategie d'optimisation

- Epsilon-greedy avec decay progressif pour couvrir davantage d'etats au debut.
- Discount factor eleve pour favoriser la livraison finale a +20 malgre les couts par step.
- Reward shaping de distance pendant le training pour recompenser le rapprochement vers la cible courante.
- Evaluation separee du training et sans exploration pour comparer les politiques apprises sur le reward Taxi-v3 standard.
- Deep Q-Learning: encodage one-hot de l'etat Taxi-v3, couche cachee ReLU, replay buffer, batch learning et synchronisation periodique du target network.

## Reproduire

```bash
python3 scripts/generate_results.py
```

Pour changer le nombre d'episodes ou les hyperparametres, utilisez l'interface web locale ou modifiez les profils dans `taxi_driver/benchmark.py`.
"""
    RESULTS_PATH.write_text(content, encoding="utf-8")
    print(f"Wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
