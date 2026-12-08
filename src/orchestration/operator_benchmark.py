"""Controlled CPU benchmark for fixed LoRA operators.

This benchmark measures tensor-space behavior only. It is a diagnostic for
operator retention and diversity, not a language-model capability result.
"""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
import time
from numbers import Integral
from pathlib import Path

import numpy as np

from operators.fixed.catalog import CROSSOVER_OPERATORS, MUTATION_OPERATORS, apply_crossover, apply_mutation
from src.genetic.lora import AdapterSpec, random_adapter


def distance(left, right) -> float:
    errors = []
    for name in left.factors:
        errors.append(np.mean((left.effective(name) - right.effective(name)) ** 2))
    return float(np.mean(errors))


def run(seeds: int = 20, output: Path = Path("experiments/results/operator_benchmark.csv")) -> list[dict]:
    if isinstance(seeds, bool) or not isinstance(seeds, Integral) or seeds < 1:
        raise ValueError("seeds must be a positive integer")
    seeds = int(seeds)
    output.parent.mkdir(parents=True, exist_ok=True)
    spec = AdapterSpec(rank=4, alpha=8)
    shapes = {"attn.q_proj": (16, 16), "ffn.up_proj": (24, 16), "delta.v_proj": (16, 16)}
    rows = []
    for seed in range(seeds):
        parent = random_adapter(shapes, spec, seed)
        other = random_adapter(shapes, spec, seed + 10000)
        target = random_adapter(shapes, spec, seed + 20000)
        parent_error = distance(parent, target)
        for name in MUTATION_OPERATORS:
            started = time.perf_counter()
            child = apply_mutation(parent, name, seed=seed + 30000, sigma=0.01)
            elapsed = time.perf_counter() - started
            child_error = distance(child, target)
            rows.append({"seed": seed, "family": "mutation", "operator": name, "parent_error": parent_error, "child_error": child_error, "improvement": parent_error - child_error, "retention": 1.0 - min(1.0, distance(child, parent) / (parent_error + 1e-12)), "elapsed_seconds": elapsed})
        for name in CROSSOVER_OPERATORS:
            started = time.perf_counter()
            child = apply_crossover(parent, other, name, seed=seed + 40000)
            elapsed = time.perf_counter() - started
            child_error = distance(child, target)
            rows.append({"seed": seed, "family": "crossover", "operator": name, "parent_error": parent_error, "child_error": child_error, "improvement": parent_error - child_error, "retention": 1.0 - min(1.0, distance(child, parent) / (parent_error + 1e-12)), "elapsed_seconds": elapsed})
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
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("experiments/results/operator_benchmark.csv"))
    args = parser.parse_args()
    run(args.seeds, args.output)
    print(args.output)
