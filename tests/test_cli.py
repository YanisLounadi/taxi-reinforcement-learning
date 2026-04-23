import subprocess
import sys


def test_help_exits_zero():
    result = subprocess.run(
        [sys.executable, "-m", "taxi_driver.cli", "--help"],
        capture_output=True,
        text=True,
    )
    # argparse --help calls SystemExit(0) but we run via subprocess
    assert result.returncode == 0
    assert "taxi-driver" in result.stdout or "usage" in result.stdout.lower()


def test_unknown_algorithm_exits_with_error():
    result = subprocess.run(
        [sys.executable, "-m", "taxi_driver.cli", "nonexistent"],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "invalid choice" in result.stderr.lower() or "error" in result.stderr.lower()


def test_valid_run_completes():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "taxi_driver.cli",
            "random",
            "-n",
            "10",
            "-t",
            "2",
            "--mode",
            "time-limited",
            "--time-limit",
            "5",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0
    assert "Results:" in result.stdout
    assert "Mean reward:" in result.stdout


def test_hyperparameter_flags():
    """CLI accepts hyperparameter tuning flags."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "taxi_driver.cli",
            "qlearning",
            "-n",
            "10",
            "-t",
            "2",
            "--mode",
            "time-limited",
            "--time-limit",
            "5",
            "--alpha",
            "0.2",
            "--gamma",
            "0.95",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0
    assert "Results:" in result.stdout
