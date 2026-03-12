from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def save_model(
    path: Path,
    *,
    agent_name: str,
    seed: int,
    hyperparams: dict[str, Any],
    episodes_trained: int,
    **arrays: np.ndarray,
) -> None:
    """Save model data and metadata to a single .npz file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "agent_name": agent_name,
        "seed": seed,
        "hyperparams": hyperparams,
        "episodes_trained": episodes_trained,
    }
    np.savez_compressed(
        path,
        _metadata_json=np.array(json.dumps(metadata)),
        **arrays,
    )


def load_model(path: Path) -> dict[str, Any]:
    """Load model data and metadata from a .npz file.

    Returns a dict with '_metadata' key (parsed JSON) and all array keys.
    """
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    try:
        data = np.load(path, allow_pickle=False)
    except Exception as e:
        raise ValueError(f"Failed to load model: {e}") from e
    result: dict[str, Any] = {}
    for key in data.files:
        if key == "_metadata_json":
            result["_metadata"] = json.loads(str(data[key]))
        else:
            result[key] = data[key]
    return result
