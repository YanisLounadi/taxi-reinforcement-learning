"""Tests for the per-run benchmark output layout."""

import json
import subprocess
import sys
from pathlib import Path


def _run_bench(output_dir: Path, *extra_args: str) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "taxi_driver.benchmark",
            "--agents",
            "random",
            "--seeds",
            "42",
            "--train-episodes",
            "20",
            "--test-episodes",
            "2",
            "--output-dir",
            str(output_dir),
            *extra_args,
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, f"stderr: {result.stderr}\nstdout: {result.stdout}"


def test_benchmark_creates_run_dir(tmp_path: Path):
    out = tmp_path / "bench_out"
    _run_bench(out)

    runs_root = out / "runs"
    assert runs_root.is_dir()
    runs = list(runs_root.iterdir())
    assert len(runs) == 1

    run_dir = runs[0]
    assert (run_dir / "manifest.json").exists()
    assert (run_dir / "results.json").exists()
    assert (run_dir / "models").is_dir()
    assert (run_dir / "plots").is_dir()
    assert any((run_dir / "models").iterdir())
    assert any((run_dir / "plots").iterdir())
    assert (out / "index.json").exists()


def test_manifest_schema(tmp_path: Path):
    out = tmp_path / "bench_out"
    _run_bench(out, "--run-name", "schema_run")

    manifest = json.loads((out / "runs" / "schema_run" / "manifest.json").read_text())
    for key in (
        "run_id",
        "started_at",
        "ended_at",
        "duration_s",
        "cli_argv",
        "git",
        "python",
        "platform",
        "agents",
        "seeds",
        "train_episodes",
        "test_episodes",
        "hyperparams_used",
        "headline",
    ):
        assert key in manifest, f"missing key: {key}"

    assert manifest["run_id"] == "schema_run"
    assert manifest["agents"] == ["random"]
    assert manifest["seeds"] == [42]
    assert "random" in manifest["headline"]
    assert "mean_reward" in manifest["headline"]["random"]


def test_two_runs_coexist(tmp_path: Path):
    out = tmp_path / "bench_out"
    _run_bench(out, "--run-name", "run_one")
    _run_bench(out, "--run-name", "run_two")

    runs = sorted(p.name for p in (out / "runs").iterdir())
    assert runs == ["run_one", "run_two"]

    index = json.loads((out / "index.json").read_text())
    assert {r["run_id"] for r in index["runs"]} == {"run_one", "run_two"}


def test_explicit_run_name_collision_errors(tmp_path: Path):
    out = tmp_path / "bench_out"
    _run_bench(out, "--run-name", "fixed")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "taxi_driver.benchmark",
            "--agents",
            "random",
            "--seeds",
            "42",
            "--train-episodes",
            "20",
            "--test-episodes",
            "2",
            "--output-dir",
            str(out),
            "--run-name",
            "fixed",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode != 0
    assert "already exists" in result.stderr.lower()
