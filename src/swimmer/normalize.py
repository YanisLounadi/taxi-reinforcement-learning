"""Running observation normalisation (Welford) for continuous control.

Swimmer's velocity components are unbounded, which saturates the actor's tanh
and collapses the TD3 policy. Normalising observations by a running mean/std
keeps activations in a sane range. Stats are JSON/npz-serialisable so the same
normalisation is reproduced at eval time after load.
"""

from __future__ import annotations

import numpy as np


class RunningMeanStd:
    def __init__(self, shape: tuple[int, ...]) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        batch_mean = x.mean(axis=0)
        batch_var = x.var(axis=0)
        batch_count = x.shape[0]

        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean = self.mean + delta * batch_count / total
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta**2 * self.count * batch_count / total
        self.var = m2 / total
        self.count = total

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        normed = (np.asarray(x, dtype=np.float64) - self.mean) / np.sqrt(
            self.var + 1e-8
        )
        return np.clip(normed, -clip, clip).astype(np.float32)

    def state(self) -> dict[str, np.ndarray]:
        return {
            "rms_mean": self.mean.copy(),
            "rms_var": self.var.copy(),
            "rms_count": np.array([self.count], dtype=np.float64),
        }

    def load_state(self, data: dict) -> None:
        if "rms_mean" in data:
            self.mean = np.asarray(data["rms_mean"], dtype=np.float64)
            self.var = np.asarray(data["rms_var"], dtype=np.float64)
            self.count = float(np.asarray(data["rms_count"]).reshape(-1)[0])
