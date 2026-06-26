"""Tests for the hyperparameter sweep module."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from taxi_driver.sweep import _config_label, _parse_param, run_sweep


def test_parse_param_floats():
    key, values = _parse_param("alpha=0.05,0.1,0.5")
    assert key == "alpha"
    assert values == [0.05, 0.1, 0.5]
    assert all(isinstance(v, float) for v in values)


def test_parse_param_int_keys():
    key, values = _parse_param("target_update_freq=20,100")
    assert key == "target_update_freq"
    assert values == [20, 100]
    assert all(isinstance(v, int) for v in values)


@pytest.mark.parametrize(
    "raw",
    [
        "alpha",  # no '='
        "alpha=0.1",  # single value: nothing to sweep
        "alpha=0.1,0.1",  # duplicates
        "hidden_sizes=64,128",  # list-valued param
        "alpha=a,b",  # not numeric
    ],
)
def test_parse_param_rejects_invalid(raw: str):
    with pytest.raises(SystemExit):
        _parse_param(raw)


def test_config_label():
    assert _config_label({"alpha": 0.1, "gamma": 0.9}) == "alpha=0.1,gamma=0.9"


def test_run_sweep_end_to_end(tmp_path: Path):
    """A tiny 2-config sweep produces sweep.json, plots and a manifest."""
    doc = run_sweep(
        agent="qlearning",
        params={"alpha": [0.1, 0.5]},
        seeds=[42, 123],
        train_episodes=50,
        test_episodes=5,
        output_dir=tmp_path,
        run_name="sweep-test",
    )

    assert doc["type"] == "sweep"
    assert len(doc["configs"]) == 2
    labels = [c["label"] for c in doc["configs"]]
    assert labels == ["alpha=0.1", "alpha=0.5"]
    for config in doc["configs"]:
        assert set(config["per_seed"].keys()) == {"42", "123"}
        for metric in ("mean_reward", "mean_steps", "success_rate"):
            for stat in ("mean", "std", "sem", "ci95"):
                assert stat in config["summary"][metric]

    run_dir = tmp_path / "runs" / "sweep-test"
    assert (run_dir / "sweep.json").exists()
    assert (run_dir / "manifest.json").exists()
    assert (run_dir / "timeseries.json").exists()
    assert (run_dir / "plots" / "sweep_convergence.png").exists()
    assert (run_dir / "plots" / "sweep_alpha_kpis.png").exists()
    # One model per config x seed
    assert (run_dir / "models" / "alpha=0.1" / "qlearning_seed42.npz").exists()
    assert (run_dir / "models" / "alpha=0.5" / "qlearning_seed123.npz").exists()

    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["type"] == "sweep"
    assert manifest["headline"]["qlearning"]["best_config"] in labels

    # The sweep run is picked up by the shared index
    index = json.loads((tmp_path / "index.json").read_text())
    assert index["runs"][0]["run_id"] == "sweep-test"


def test_run_sweep_cartesian_product(tmp_path: Path):
    doc = run_sweep(
        agent="qlearning",
        params={"alpha": [0.1, 0.5], "gamma": [0.9, 0.99]},
        seeds=[42],
        train_episodes=20,
        test_episodes=3,
        output_dir=tmp_path,
        run_name="sweep-grid",
    )
    labels = [c["label"] for c in doc["configs"]]
    assert labels == [
        "alpha=0.1,gamma=0.9",
        "alpha=0.1,gamma=0.99",
        "alpha=0.5,gamma=0.9",
        "alpha=0.5,gamma=0.99",
    ]
