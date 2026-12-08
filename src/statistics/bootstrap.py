from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Iterable, Tuple

import numpy as np


def _validate_request(samples: int, confidence: float) -> None:
    if isinstance(samples, bool) or not isinstance(samples, Integral) or samples < 1:
        raise ValueError("samples must be a positive integer")
    if isinstance(confidence, bool) or not isinstance(confidence, Real) or not math.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must be finite and strictly between zero and one")


def _as_finite_vector(values: Iterable[float], name: str) -> np.ndarray:
    array = np.asarray(list(values), dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must contain at least one scalar value")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def bootstrap_mean_ci(values: Iterable[float], *, seed: int = 0, samples: int = 5000, confidence: float = 0.95) -> Tuple[float, float, float]:
    _validate_request(samples, confidence)
    array = _as_finite_vector(values, "values")
    rng = np.random.default_rng(seed)
    means = rng.choice(array, size=(samples, array.size), replace=True).mean(axis=1)
    tail = (1 - confidence) / 2
    return float(array.mean()), float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))


def paired_bootstrap(left: Iterable[float], right: Iterable[float], *, seed: int = 0, samples: int = 5000, confidence: float = 0.95) -> Tuple[float, float, float]:
    _validate_request(samples, confidence)
    left_array = _as_finite_vector(left, "left values")
    right_array = _as_finite_vector(right, "right values")
    if left_array.size != right_array.size:
        raise ValueError("paired inputs must have the same number of values")
    differences = left_array - right_array
    return bootstrap_mean_ci(differences, seed=seed, samples=samples, confidence=confidence)
