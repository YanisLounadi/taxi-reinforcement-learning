"""Unit tests for the dashboard data module (pure functions, no Streamlit)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from taxi_driver.dashboard import data as D


@pytest.fixture()
def fake_output_dir(tmp_path: Path) -> Path:
    runs = tmp_path / "runs"
    runs.mkdir()
    manifests = [
        {
            "run_id": "run_a",
            "started_at": "2026-04-20T10:00:00Z",
            "duration_s": 12.0,
            "agents": ["random", "qlearning"],
            "seeds": [42, 123],
            "train_episodes": 100,
            "test_episodes": 10,
            "git": {
                "sha": "abc1234def",
                "short_sha": "abc1234",
                "branch": "main",
                "dirty": False,
            },
            "hyperparams_used": {"qlearning": {"alpha": 0.1, "gamma": 0.99}},
            "headline": {
                "random": {
                    "mean_reward": -200.0,
                    "success_rate": 0.0,
                    "training_time": 1.0,
                },
                "qlearning": {
                    "mean_reward": 7.5,
                    "success_rate": 1.0,
                    "training_time": 4.0,
                },
            },
        },
        {
            "run_id": "run_b",
            "started_at": "2026-04-21T10:00:00Z",
            "duration_s": 15.0,
            "agents": ["random", "qlearning"],
            "seeds": [42],
            "train_episodes": 200,
            "test_episodes": 10,
            "git": {
                "sha": "xyz9876abc",
                "short_sha": "xyz9876",
                "branch": "main",
                "dirty": True,
            },
            "hyperparams_used": {"qlearning": {"alpha": 0.2, "gamma": 0.99}},
            "headline": {
                "random": {
                    "mean_reward": -190.0,
                    "success_rate": 0.0,
                    "training_time": 1.2,
                },
                "qlearning": {
                    "mean_reward": 8.0,
                    "success_rate": 1.0,
                    "training_time": 4.5,
                },
            },
        },
    ]
    for m in manifests:
        run_dir = runs / m["run_id"]
        run_dir.mkdir()
        (run_dir / "manifest.json").write_text(json.dumps(m))
        (run_dir / "results.json").write_text(
            json.dumps(
                {
                    "per_seed": {a: {} for a in m["agents"]},
                    "summary": {
                        a: {
                            k: {"mean": 0.0, "std": 0.0}
                            for k in (
                                "mean_reward",
                                "mean_steps",
                                "success_rate",
                                "training_time",
                            )
                        }
                        for a in m["agents"]
                    },
                }
            )
        )

    index = {
        "runs": [
            {
                "run_id": m["run_id"],
                "started_at": m["started_at"],
                "duration_s": m["duration_s"],
                "agents": m["agents"],
                "seeds": m["seeds"],
                "train_episodes": m["train_episodes"],
                "git_sha": m["git"]["sha"],
                "headline": m["headline"],
            }
            for m in manifests
        ]
    }
    (tmp_path / "index.json").write_text(json.dumps(index))
    return tmp_path


def test_load_index_sorts_newest_first(fake_output_dir: Path):
    runs = D.load_index(fake_output_dir)
    assert [r["run_id"] for r in runs] == ["run_b", "run_a"]


def test_load_index_missing_returns_empty(tmp_path: Path):
    assert D.load_index(tmp_path) == []


def test_load_manifest_and_results(fake_output_dir: Path):
    m = D.load_manifest("run_a", base=fake_output_dir)
    assert m is not None
    assert m["run_id"] == "run_a"
    r = D.load_results("run_a", base=fake_output_dir)
    assert r is not None
    assert "per_seed" in r and "summary" in r


def test_load_manifest_missing(fake_output_dir: Path):
    assert D.load_manifest("nope", base=fake_output_dir) is None


def test_headline_table_shape(fake_output_dir: Path):
    runs = D.load_index(fake_output_dir)
    rows = D.headline_table(runs)
    assert {r["run_id"] for r in rows} == {"run_a", "run_b"}
    first = rows[0]
    assert "qlearning_reward" in first
    assert "qlearning_success" in first


def test_manifest_diff_detects_changes(fake_output_dir: Path):
    m_a = D.load_manifest("run_a", base=fake_output_dir)
    m_b = D.load_manifest("run_b", base=fake_output_dir)
    diff = D.manifest_diff([m_a, m_b])
    assert "train_episodes" in diff
    assert diff["train_episodes"] == [100, 200]
    assert "seeds" in diff
    assert "hp.qlearning.alpha" in diff
    assert diff["hp.qlearning.alpha"] == [0.1, 0.2]
    # Unchanged keys should not appear
    assert "hp.qlearning.gamma" not in diff


def test_manifest_diff_identical():
    m = {
        "train_episodes": 100,
        "seeds": [42],
        "agents": ["random"],
        "git": {"short_sha": "a"},
        "hyperparams_used": {},
    }
    assert D.manifest_diff([m, m]) == {}


def test_sample_efficiency_learning():
    # Reward that grows steadily from -10 to 10
    rewards = list(range(-100, 100, 2))  # 100 values
    ep = D.sample_efficiency(rewards, threshold_ratio=0.9)
    assert ep is not None
    assert ep < len(rewards)


def test_sample_efficiency_flat_negative():
    rewards = [-50.0] * 500
    assert D.sample_efficiency(rewards) is None


def test_sample_efficiency_empty():
    assert D.sample_efficiency([]) is None


def test_exhaustive_state_table_aggregates_across_seeds():
    from taxi_driver.dashboard.data import exhaustive_state_table

    # State 2: row 0, col 0, passenger R (0), dest Y (2)
    agent_ts = {
        "42": {
            "test_initial_states": [2, 6],
            "test_episode_successes": [True, False],
            "test_episode_steps": [10, 200],
        },
        "123": {
            "test_initial_states": [2, 6],
            "test_episode_successes": [True, True],
            "test_episode_steps": [12, 14],
        },
    }
    rows = exhaustive_state_table(agent_ts)
    assert len(rows) == 2
    first = rows[0]
    assert first["state"] == 2
    assert (first["row"], first["col"]) == (0, 0)
    assert first["passenger"] == "R"
    assert first["destination"] == "Y"
    assert first["success_rate"] == 1.0
    assert first["mean_steps"] == 11.0
    second = rows[1]
    assert second["state"] == 6
    assert second["success_rate"] == 0.5


def test_exhaustive_state_table_empty_for_sampled_runs():
    from taxi_driver.dashboard.data import exhaustive_state_table

    agent_ts = {
        "42": {
            "test_initial_states": [None, None],
            "test_episode_successes": [True, False],
            "test_episode_steps": [10, 200],
        }
    }
    assert exhaustive_state_table(agent_ts) == []
    assert exhaustive_state_table({}) == []
