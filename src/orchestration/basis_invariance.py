"""Test whether crossover depends on the arbitrary LoRA factor basis."""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
from numbers import Integral
from pathlib import Path

import numpy as np

from src.genetic.lora import Adapter, AdapterSpec, crossover, random_adapter


def reparameterize(adapter: Adapter, seed: int) -> Adapter:
    rng = np.random.default_rng(seed)
    transformed = adapter.clone(seed=adapter.seed + 100000)
    for name, (a, b) in adapter.factors.items():
        q, _ = np.linalg.qr(rng.normal(size=(adapter.spec.rank, adapter.spec.rank)))
        transformed.factors[name] = (q @ a, b @ q.T)
    return transformed


def run(seeds: int = 1000, output: Path = Path("experiments/results/basis_invariance.csv")) -> list[dict]:
    if isinstance(seeds, bool) or not isinstance(seeds, Integral) or seeds < 1:
        raise ValueError("seeds must be a positive integer")
    seeds = int(seeds)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    spec = AdapterSpec(rank=4, alpha=8)
    shapes = {"attn.q_proj": (16, 16), "ffn.up_proj": (24, 16)}
    rows = []
    for seed in range(seeds):
        left = random_adapter(shapes, spec, seed)
        right = random_adapter(shapes, spec, seed + 2000)
        left_equiv = reparameterize(left, seed + 4000)
        right_equiv = reparameterize(right, seed + 6000)
        for operator in ("factor_interpolation", "effective_interpolation", "svd_subspace"):
            direct = crossover(left, right, operator, seed=seed + 8000)
            equivalent = crossover(left_equiv, right_equiv, operator, seed=seed + 8000)
            direct_effective = np.concatenate([direct.effective(name).ravel() for name in shapes])
            equivalent_effective = np.concatenate([equivalent.effective(name).ravel() for name in shapes])
            rows.append({"seed": seed, "operator": operator, "effective_difference": float(np.linalg.norm(direct_effective - equivalent_effective)), "direct_norm": float(np.linalg.norm(direct_effective))})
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=Path("experiments/results/basis_invariance.csv"))
    args = parser.parse_args()
    run(args.seeds, args.output)
    print(args.output)
