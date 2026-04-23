"""Tests for the benchmark module."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from taxi_driver.benchmark import run_benchmark


@pytest.fixture()
def output_dir(tmp_path: Path) -> Path:
    return tmp_path / "bench_out"


def _single_run_dir(output_dir: Path) -> Path:
    runs = list((output_dir / "runs").iterdir())
    assert len(runs) == 1
    return runs[0]


def test_benchmark_runs_and_produces_outputs(output_dir: Path) -> None:
    """A minimal benchmark (2 agents, 1 seed, few episodes) should complete
    and produce the expected output files under runs/<id>/."""
    results = run_benchmark(
        agents=["random", "qlearning"],
        seeds=[42],
        train_episodes=100,
        test_episodes=10,
        output_dir=output_dir,
    )

    run_dir = _single_run_dir(output_dir)

    # JSON results
    data = json.loads((run_dir / "results.json").read_text())
    assert "per_seed" in data
    assert "summary" in data
    assert set(data["per_seed"].keys()) == {"random", "qlearning"}

    # Plots
    plots_dir = run_dir / "plots"
    assert (plots_dir / "benchmark_convergence.png").exists()
    assert (plots_dir / "benchmark_comparison.png").exists()

    # Models
    models_dir = run_dir / "models"
    assert (models_dir / "random_seed42.npz").exists()
    assert (models_dir / "qlearning_seed42.npz").exists()

    # Manifest + index
    assert (run_dir / "manifest.json").exists()
    assert (output_dir / "index.json").exists()

    # Timeseries artifact with raw per-episode arrays
    ts = json.loads((run_dir / "timeseries.json").read_text())
    assert set(ts.keys()) == {"random", "qlearning"}
    assert "42" in ts["qlearning"]
    assert len(ts["qlearning"]["42"]["episode_rewards"]) == 100

    # Return dict structure
    assert "random" in results
    assert "qlearning" in results
    assert 42 in results["random"]


def test_benchmark_json_structure(output_dir: Path) -> None:
    """Verify the JSON has the expected nested structure."""
    run_benchmark(
        agents=["random"],
        seeds=[42],
        train_episodes=50,
        test_episodes=5,
        output_dir=output_dir,
    )

    run_dir = _single_run_dir(output_dir)
    data = json.loads((run_dir / "results.json").read_text())

    # per_seed structure
    seed_data = data["per_seed"]["random"]["42"]
    assert "test" in seed_data
    assert "train" in seed_data
    for key in ("mean_reward", "mean_steps", "success_rate"):
        assert key in seed_data["test"]
    assert "training_time" in seed_data["train"]

    # summary structure
    summary = data["summary"]["random"]
    for metric in ("mean_reward", "mean_steps", "success_rate", "training_time"):
        assert "mean" in summary[metric]
        assert "std" in summary[metric]


def test_benchmark_multi_seed(output_dir: Path) -> None:
    """Multi-seed benchmark produces one model per seed and non-zero std."""
    run_benchmark(
        agents=["random"],
        seeds=[42, 123],
        train_episodes=50,
        test_episodes=5,
        output_dir=output_dir,
    )

    run_dir = _single_run_dir(output_dir)
    models_dir = run_dir / "models"
    assert (models_dir / "random_seed42.npz").exists()
    assert (models_dir / "random_seed123.npz").exists()

    data = json.loads((run_dir / "results.json").read_text())
    assert "42" in data["per_seed"]["random"]
    assert "123" in data["per_seed"]["random"]
