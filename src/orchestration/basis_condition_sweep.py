"""Measure crossover sensitivity under increasingly ill-conditioned LoRA bases.

This synthetic tensor diagnostic separates exact factor reparameterization from
the downstream model-utility question. It does not train a model or measure
coding-task performance.
"""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
from numbers import Integral
from pathlib import Path

import numpy as np

from src.genetic.lora import Adapter, AdapterSpec, crossover, random_adapter


CONDITION_NUMBERS = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0)
OPERATORS = ("factor_interpolation", "effective_interpolation", "svd_subspace")
SHAPES = {"attn.q_proj": (16, 16), "ffn.up_proj": (24, 16)}


def _basis_matrix(rank: int, condition_number: float, rng: np.random.Generator) -> np.ndarray:
    left, _ = np.linalg.qr(rng.normal(size=(rank, rank)))
    right, _ = np.linalg.qr(rng.normal(size=(rank, rank)))
    singular_values = np.geomspace(1.0, condition_number, rank)
    return left @ np.diag(singular_values) @ right.T


def reparameterize(adapter: Adapter, condition_number: float, seed: int) -> Adapter:
    """Return equivalent factors ``(Q A, B Q^-1)`` in a chosen basis."""
    rng = np.random.default_rng(seed)
    transformed = adapter.clone(seed=adapter.seed + 100_000)
    for name, (a, b) in adapter.factors.items():
        q = _basis_matrix(adapter.spec.rank, condition_number, rng)
        q_inverse = np.linalg.inv(q)
        transformed.factors[name] = (
            (q @ a.astype(np.float64)).astype(a.dtype),
            (b.astype(np.float64) @ q_inverse).astype(b.dtype),
        )
    return transformed


def _relative_factor_error(original: Adapter, equivalent: Adapter) -> float:
    numerator_squared = 0.0
    denominator_squared = 0.0
    for name in original.factors:
        left = original.effective(name).astype(np.float64)
        right = equivalent.effective(name).astype(np.float64)
        numerator_squared += float(np.sum((left - right) ** 2))
        denominator_squared += float(np.sum(left**2))
    return float(np.sqrt(numerator_squared) / (np.sqrt(denominator_squared) + 1e-12))


def run(
    seeds: int = 100,
    output: Path = Path("experiments/results/basis_condition_sweep.csv"),
) -> list[dict]:
    if isinstance(seeds, bool) or not isinstance(seeds, Integral) or seeds < 1:
        raise ValueError("seeds must be a positive integer")
    seeds = int(seeds)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    spec = AdapterSpec(rank=4, alpha=8)
    rows = []
    for seed in range(seeds):
        left = random_adapter(SHAPES, spec, seed)
        right = random_adapter(SHAPES, spec, seed + 2_000)
        for condition_index, condition_number in enumerate(CONDITION_NUMBERS):
            left_equivalent = reparameterize(
                left,
                condition_number,
                seed + 10_000 + condition_index * 100_000,
            )
            right_equivalent = reparameterize(
                right,
                condition_number,
                seed + 50_000 + condition_index * 100_000,
            )
            parent_factor_error = max(
                _relative_factor_error(left, left_equivalent),
                _relative_factor_error(right, right_equivalent),
            )
            for operator_index, operator in enumerate(OPERATORS):
                direct = crossover(left, right, operator, seed=seed + 80_000 + operator_index)
                transformed = crossover(
                    left_equivalent,
                    right_equivalent,
                    operator,
                    seed=seed + 80_000 + operator_index,
                )
                direct_vector = np.concatenate(
                    [direct.effective(name).astype(np.float64).ravel() for name in SHAPES]
                )
                transformed_vector = np.concatenate(
                    [transformed.effective(name).astype(np.float64).ravel() for name in SHAPES]
                )
                difference = float(np.linalg.norm(direct_vector - transformed_vector))
                direct_norm = float(np.linalg.norm(direct_vector))
                rows.append({
                    "seed": seed,
                    "condition_number": condition_number,
                    "operator": operator,
                    "effective_difference": difference,
                    "relative_difference": difference / (direct_norm + 1e-12),
                    "parent_factor_error": parent_factor_error,
                    "direct_norm": direct_norm,
                })

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, output)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/results/basis_condition_sweep.csv"),
    )
    args = parser.parse_args()
    rows = run(args.seeds, args.output)
    print(f"Wrote {len(rows)} condition/operator/seed rows to {args.output}")


if __name__ == "__main__":
    main()
