"""Shared statistics helpers: sample std, SEM and Student-t 95% CIs.

Benchmarks aggregate over a handful of seeds (typically 5), where the normal
approximation badly understates uncertainty — hence Student's t.
"""

from __future__ import annotations

import numpy as np

# Two-sided 95% t critical values by degrees of freedom (n - 1).
# Falls back to the normal approximation (1.96) beyond df=30.
_T95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042,
}  # fmt: skip


def t95(df: int) -> float:
    if df in _T95:
        return _T95[df]
    for known in sorted(_T95, reverse=True):
        if df > known:
            return _T95[known]
    return 1.96


def stats(values: list[float]) -> dict[str, float]:
    """mean / sample std (ddof=1) / SEM / half-width of the 95% CI."""
    n = len(values)
    mean = float(np.mean(values))
    if n < 2:
        return {"mean": mean, "std": 0.0, "sem": 0.0, "ci95": 0.0}
    std = float(np.std(values, ddof=1))
    sem = std / float(np.sqrt(n))
    return {"mean": mean, "std": std, "sem": sem, "ci95": t95(n - 1) * sem}


def ci95_ribbon(arr: np.ndarray) -> np.ndarray:
    """Per-column CI95 half-width for a (n_runs, n_points) array."""
    n = arr.shape[0]
    if n < 2:
        return np.zeros(arr.shape[1])
    sem = arr.std(axis=0, ddof=1) / np.sqrt(n)
    return t95(n - 1) * sem
