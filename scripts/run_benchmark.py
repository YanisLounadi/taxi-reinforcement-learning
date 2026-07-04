#!/usr/bin/env python3
"""Run Taxi Driver benchmarks from the command line."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from taxi_driver.benchmark import DEFAULT_PROFILES, AgentRunConfig, run_comparison


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-episodes", type=int, default=None)
    parser.add_argument("--evaluation-episodes", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--prefer-local-env", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def override_profile(profile: AgentRunConfig, args) -> AgentRunConfig:
    values = asdict(profile)
    for key in ("training_episodes", "evaluation_episodes", "max_steps", "seed"):
        cli_key = key.replace("_", "-")
        value = getattr(args, key)
        if value is not None:
            values[key] = value
    if args.prefer_local_env:
        values["prefer_gymnasium"] = False
    return AgentRunConfig(**values)


def main():
    args = parse_args()
    configs = [override_profile(profile, args) for profile in DEFAULT_PROFILES]
    payload = run_comparison(configs)
    serialized = json.dumps(payload, indent=2)
    if args.output:
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
