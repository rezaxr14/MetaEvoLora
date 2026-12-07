from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np


def bootstrap_mean_ci(values: Iterable[float], *, seed: int = 0, samples: int = 5000, confidence: float = 0.95) -> Tuple[float, float, float]:
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        raise ValueError("values cannot be empty")
    rng = np.random.default_rng(seed)
    means = rng.choice(array, size=(samples, array.size), replace=True).mean(axis=1)
    tail = (1 - confidence) / 2
    return float(array.mean()), float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))


def paired_bootstrap(left: Iterable[float], right: Iterable[float], *, seed: int = 0, samples: int = 5000, confidence: float = 0.95) -> Tuple[float, float, float]:
    differences = np.asarray(list(left), dtype=float) - np.asarray(list(right), dtype=float)
    return bootstrap_mean_ci(differences, seed=seed, samples=samples, confidence=confidence)
