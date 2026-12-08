"""Dependency-light LoRA tensor operators.

The representation uses per-module factors A with shape (rank, in_features)
and B with shape (out_features, rank), so the effective update is B @ A.
NumPy is sufficient for CPU smoke tests. A Torch adapter can be added around
the same pure array operations when the model environment is available.
"""

from __future__ import annotations

import math
from numbers import Integral, Real
from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np


Array = np.ndarray
Factors = Tuple[Array, Array]


@dataclass(frozen=True)
class AdapterSpec:
    rank: int
    alpha: float
    dropout: float = 0.05

    def __post_init__(self) -> None:
        if isinstance(self.rank, bool) or not isinstance(self.rank, Integral) or self.rank <= 0:
            raise ValueError("rank must be a positive integer")
        if isinstance(self.alpha, bool) or not isinstance(self.alpha, Real) or not math.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be finite and greater than zero")
        if isinstance(self.dropout, bool) or not isinstance(self.dropout, Real) or not math.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ValueError("dropout must be finite and in [0, 1)")


@dataclass
class Adapter:
    factors: Dict[str, Factors]
    spec: AdapterSpec
    seed: int
    metadata: Dict[str, object] = field(default_factory=dict)

    def clone(self, *, seed: Optional[int] = None) -> "Adapter":
        return Adapter(
            {name: (a.copy(), b.copy()) for name, (a, b) in self.factors.items()},
            self.spec,
            self.seed if seed is None else seed,
            dict(self.metadata),
        )

    def effective(self, name: str) -> Array:
        a, b = self.factors[name]
        return b @ a


def validate_adapter(adapter: Adapter, *, atol: float = 1e-6) -> None:
    if not isinstance(adapter, Adapter):
        raise ValueError("adapter must be an Adapter")
    if not isinstance(adapter.spec, AdapterSpec):
        raise ValueError("adapter spec must be an AdapterSpec")
    if isinstance(adapter.seed, bool) or not isinstance(adapter.seed, Integral):
        raise ValueError("adapter seed must be an integer")
    if not isinstance(adapter.metadata, dict):
        raise ValueError("adapter metadata must be a dictionary")
    if not isinstance(adapter.factors, Mapping):
        raise ValueError("adapter factors must be a mapping")
    if not adapter.factors:
        raise ValueError("adapter has no modules")
    rank = adapter.spec.rank
    if rank <= 0:
        raise ValueError("rank must be positive")
    if not math.isfinite(adapter.spec.alpha) or adapter.spec.alpha <= 0:
        raise ValueError("alpha must be finite and greater than zero")
    if not math.isfinite(adapter.spec.dropout) or not 0 <= adapter.spec.dropout < 1:
        raise ValueError("dropout must be finite and in [0, 1)")
    for name, pair in adapter.factors.items():
        if not isinstance(name, str) or not name:
            raise ValueError("module names must be non-empty strings")
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"{name}: factors must contain a pair of matrices")
        a, b = pair
        if not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray):
            raise ValueError(f"{name}: factors must be NumPy arrays")
        if a.ndim != 2 or b.ndim != 2:
            raise ValueError(f"{name}: factors must be matrices")
        if min(a.shape) <= 0 or min(b.shape) <= 0:
            raise ValueError(f"{name}: factor dimensions must be positive")
        if a.shape[0] != rank or b.shape[1] != rank:
            raise ValueError(f"{name}: factor rank does not match spec")
        if not np.issubdtype(a.dtype, np.floating) or not np.issubdtype(b.dtype, np.floating):
            raise ValueError(f"{name}: factors must use floating-point dtypes")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"{name}: non-finite tensor value")


def random_adapter(module_shapes: Mapping[str, Tuple[int, int]], spec: AdapterSpec, seed: int) -> Adapter:
    if not isinstance(module_shapes, Mapping):
        raise ValueError("module_shapes must be a mapping")
    if not isinstance(spec, AdapterSpec):
        raise ValueError("spec must be an AdapterSpec")
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValueError("seed must be an integer")
    normalized_shapes: dict[str, tuple[int, int]] = {}
    for name, shape in module_shapes.items():
        if not isinstance(name, str) or not name:
            raise ValueError("module names must be non-empty strings")
        if not isinstance(shape, (tuple, list)) or len(shape) != 2:
            raise ValueError(f"{name}: module shape must contain output and input dimensions")
        out_dim, in_dim = shape
        if any(
            isinstance(dimension, bool)
            or not isinstance(dimension, Integral)
            or dimension <= 0
            for dimension in (out_dim, in_dim)
        ):
            raise ValueError(f"{name}: module dimensions must be positive integers")
        normalized_shapes[name] = (int(out_dim), int(in_dim))
    if not normalized_shapes:
        raise ValueError("module_shapes must contain at least one module")
    seed = int(seed)
    rng = np.random.default_rng(seed)
    factors = {
        name: (
            rng.normal(0.0, 0.02, size=(spec.rank, in_dim)).astype(np.float32),
            rng.normal(0.0, 0.02, size=(out_dim, spec.rank)).astype(np.float32),
        )
        for name, (out_dim, in_dim) in normalized_shapes.items()
    }
    adapter = Adapter(factors, spec, seed)
    validate_adapter(adapter)
    return adapter


def _module_subset(names: Iterable[str], fraction: float, rng: np.random.Generator) -> set[str]:
    names = list(names)
    if fraction == 0:
        return set()
    count = max(1, int(round(len(names) * fraction)))
    return set(rng.choice(names, size=min(count, len(names)), replace=False).tolist())


def _from_effective(effective: Array, rank: int) -> Factors:
    u, singular, vt = np.linalg.svd(effective, full_matrices=False)
    rank = min(rank, len(singular))
    root = np.sqrt(np.maximum(singular[:rank], 0.0))
    b = (u[:, :rank] * root[None, :]).astype(np.float32)
    a = (root[:, None] * vt[:rank, :]).astype(np.float32)
    return a, b


def mutate(
    parent: Adapter,
    kind: str,
    *,
    sigma: float = 0.01,
    fraction: float = 0.33,
    seed: int = 0,
) -> Adapter:
    """Apply one fixed mutation operator and preserve LoRA rank."""
    validate_adapter(parent)
    if isinstance(sigma, bool) or not isinstance(sigma, Real) or not math.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and non-negative")
    if isinstance(fraction, bool) or not isinstance(fraction, Real) or not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("fraction must be finite and in [0, 1]")
    rng = np.random.default_rng(seed)
    child = parent.clone(seed=seed)
    selected = _module_subset(parent.factors, fraction, rng)
    for name, (a, b) in parent.factors.items():
        ca, cb = child.factors[name]
        if kind == "gaussian":
            ca += rng.normal(0, sigma, ca.shape).astype(np.float32)
            cb += rng.normal(0, sigma, cb.shape).astype(np.float32)
        elif kind == "layer_selective":
            if name in selected:
                ca += rng.normal(0, sigma, ca.shape).astype(np.float32)
                cb += rng.normal(0, sigma, cb.shape).astype(np.float32)
        elif kind == "component_masking":
            effective = parent.effective(name)
            u, s, vt = np.linalg.svd(effective, full_matrices=False)
            keep = rng.random(len(s)) > fraction
            masked = (u * (s * keep)[None, :]) @ vt
            ca[:], cb[:] = _from_effective(masked, parent.spec.rank)
        elif kind == "svd_singular_value":
            effective = parent.effective(name)
            u, s, vt = np.linalg.svd(effective, full_matrices=False)
            s *= np.exp(rng.normal(0, sigma, s.shape))
            ca[:], cb[:] = _from_effective((u * s[None, :]) @ vt, parent.spec.rank)
        elif kind == "subspace_rotation":
            effective = parent.effective(name)
            u, singular, vt = np.linalg.svd(effective, full_matrices=False)
            rank = parent.spec.rank
            if len(singular) < rank:
                raise ValueError(f"{name}: rank exceeds effective matrix dimensions")
            raw = rng.normal(0.0, 1.0, size=(rank, rank))
            skew = raw - raw.T
            rotation, triangular = np.linalg.qr(np.eye(rank) + sigma * skew)
            signs = np.where(np.diag(triangular) < 0.0, -1.0, 1.0)
            rotation = rotation @ np.diag(signs)
            root = np.sqrt(np.maximum(singular[:rank], 0.0))
            cb[:] = (u[:, :rank] @ rotation * root[None, :]).astype(np.float32)
            ca[:] = (root[:, None] * vt[:rank, :]).astype(np.float32)
        elif kind == "adaptive_magnitude":
            scale = sigma * (np.linalg.norm(np.concatenate([a.ravel(), b.ravel()])) + 1e-8)
            ca += rng.normal(0, scale / np.sqrt(ca.size), ca.shape).astype(np.float32)
            cb += rng.normal(0, scale / np.sqrt(cb.size), cb.shape).astype(np.float32)
        else:
            raise ValueError(f"unknown mutation kind: {kind}")
    child.metadata.update({"operator": kind, "parent": parent.seed, "sigma": sigma})
    validate_adapter(child)
    return child


def crossover(
    left: Adapter,
    right: Adapter,
    kind: str,
    *,
    mix: float = 0.5,
    seed: int = 0,
) -> Adapter:
    """Combine two same-spec adapters in factor or effective-weight space."""
    validate_adapter(left)
    validate_adapter(right)
    if left.spec != right.spec or left.factors.keys() != right.factors.keys():
        raise ValueError("parents must have matching specs and modules")
    if isinstance(mix, bool) or not isinstance(mix, Real) or not math.isfinite(mix) or not 0 <= mix <= 1:
        raise ValueError("mix must be finite and in [0, 1]")
    rng = np.random.default_rng(seed)
    child = left.clone(seed=seed)
    for name, (la, lb) in left.factors.items():
        ra, rb = right.factors[name]
        if kind == "factor_interpolation":
            child.factors[name] = (mix * la + (1 - mix) * ra, mix * lb + (1 - mix) * rb)
        elif kind == "module_selective":
            child.factors[name] = (la.copy(), lb.copy()) if rng.random() < mix else (ra.copy(), rb.copy())
        elif kind == "effective_interpolation":
            child.factors[name] = _from_effective(mix * (lb @ la) + (1 - mix) * (rb @ ra), left.spec.rank)
        elif kind == "svd_subspace":
            left_u, left_s, left_vt = np.linalg.svd(lb @ la, full_matrices=False)
            right_u, right_s, right_vt = np.linalg.svd(rb @ ra, full_matrices=False)
            rank = left.spec.rank
            if min(len(left_s), len(right_s)) < rank:
                raise ValueError(f"{name}: rank exceeds effective matrix dimensions")
            take_left = rng.random(rank) < mix
            u = np.where(take_left[None, :], left_u[:, :rank], right_u[:, :rank])
            singular = np.where(take_left, left_s[:rank], right_s[:rank])
            vt = np.where(take_left[:, None], left_vt[:rank, :], right_vt[:rank, :])
            root = np.sqrt(np.maximum(singular, 0.0))
            a = (root[:, None] * vt).astype(np.float32)
            b = (u * root[None, :]).astype(np.float32)
            child.factors[name] = (a, b)
        elif kind == "dare_merge":
            mask_a = rng.random(la.shape) > 0.5
            mask_b = rng.random(lb.shape) > 0.5
            child.factors[name] = (np.where(mask_a, la, ra), np.where(mask_b, lb, rb))
        elif kind == "extrapolative":
            child.factors[name] = (la + mix * (la - ra), lb + mix * (lb - rb))
        else:
            raise ValueError(f"unknown crossover kind: {kind}")
    child.metadata.update({"operator": kind, "parents": [left.seed, right.seed], "mix": mix})
    validate_adapter(child)
    return child


@dataclass
class AdapterArchive:
    records: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.records, list):
            raise ValueError("archive records must be a list")
        self.records = [self._normalize_record(record, index) for index, record in enumerate(self.records)]

    @staticmethod
    def _normalize_record(record: object, index: int) -> dict:
        location = f"archive record {index}"
        if not isinstance(record, Mapping):
            raise ValueError(f"{location} must be a mapping")
        seed = record.get("seed")
        generation = record.get("generation")
        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError(f"{location} seed must be a non-negative integer")
        if isinstance(generation, bool) or not isinstance(generation, Integral) or generation < 0:
            raise ValueError(f"{location} generation must be a non-negative integer")
        fitness = record.get("fitness")
        if not isinstance(fitness, Mapping) or not fitness:
            raise ValueError(f"{location} fitness must be a non-empty mapping")
        normalized_fitness = {}
        for name, value in fitness.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"{location} fitness names must be non-empty strings")
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{location} fitness values must be finite numbers")
            normalized_fitness[name] = float(value)
        metadata = record.get("metadata")
        if not isinstance(metadata, Mapping):
            raise ValueError(f"{location} metadata must be a mapping")
        modules = record.get("modules")
        if not isinstance(modules, list) or not modules or any(
            not isinstance(name, str) or not name for name in modules
        ):
            raise ValueError(f"{location} modules must be a non-empty list of names")
        normalized = dict(record)
        normalized.update({
            "seed": int(seed),
            "generation": int(generation),
            "fitness": normalized_fitness,
            "metadata": dict(metadata),
            "modules": list(modules),
        })
        return normalized

    def add(self, adapter: Adapter, fitness: Mapping[str, float], generation: int) -> None:
        validate_adapter(adapter)
        if isinstance(generation, bool) or not isinstance(generation, Integral) or generation < 0:
            raise ValueError("generation must be a non-negative integer")
        if not isinstance(fitness, Mapping) or not fitness:
            raise ValueError("fitness must be a non-empty mapping")
        normalized_fitness = {}
        for name, value in fitness.items():
            if not isinstance(name, str) or not name:
                raise ValueError("fitness metric names must be non-empty strings")
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"fitness metric {name} must be finite and numeric")
            normalized_fitness[name] = float(value)
        self.records.append(self._normalize_record({
            "seed": int(adapter.seed),
            "generation": int(generation),
            "fitness": normalized_fitness,
            "metadata": dict(adapter.metadata),
            "modules": sorted(adapter.factors),
        }, len(self.records)))

    def best(self, metric: str) -> Optional[dict]:
        eligible = [r for r in self.records if metric in r["fitness"]]
        return max(eligible, key=lambda r: r["fitness"][metric]) if eligible else None
