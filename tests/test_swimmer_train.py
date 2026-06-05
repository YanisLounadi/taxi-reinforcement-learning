"""Smoke tests for the Swimmer training pipeline and its artifacts."""

from __future__ import annotations

import json

from swimmer.train import _episode_marks, train_swimmer


def test_episode_marks_include_zero_and_total():
    marks = _episode_marks(100, [0.0, 0.25, 0.5, 1.0])
    assert marks[0] == 0
    assert marks[-1] == 100
    assert marks == sorted(set(marks))


def test_pipeline_writes_artifacts_without_video(tmp_path):
    manifest = train_swimmer(
        "swimmer-dqn",
        episodes=4,
        seed=42,
        n_bins=3,
        hyperparams={"batch_size": 16},
        output_dir=tmp_path,
        record_video=False,
        checkpoint_fractions=[0.0, 1.0],
        max_episode_steps=20,
    )
    run_dir = tmp_path / "runs" / manifest["run_id"]
    assert (run_dir / "manifest.json").exists()
    assert (run_dir / "timeseries.json").exists()
    assert (run_dir / "checkpoints.json").exists()
    # No video env => no videos directory content.
    assert not list((run_dir / "videos").glob("*.mp4"))

    ts = json.loads((run_dir / "timeseries.json").read_text())
    assert len(ts["episode_rewards"]) == 4
    assert manifest["agent"] == "swimmer-dqn"
    assert manifest["env_id"] == "Swimmer-v5"


def test_pipeline_with_video_produces_mp4(tmp_path):
    manifest = train_swimmer(
        "swimmer-dqn",
        episodes=2,
        seed=1,
        n_bins=3,
        hyperparams={"batch_size": 16},
        output_dir=tmp_path,
        record_video=True,
        checkpoint_fractions=[0.0, 1.0],
        max_episode_steps=15,
        video_fps=10,
    )
    run_dir = tmp_path / "runs" / manifest["run_id"]
    checkpoints = json.loads((run_dir / "checkpoints.json").read_text())
    assert len(checkpoints) >= 2
    for cp in checkpoints:
        assert (run_dir / cp["video"]).exists()
        assert (run_dir / cp["model"]).exists()
    assert (run_dir / "videos" / "progression.mp4").exists()
