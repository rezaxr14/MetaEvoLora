"""Generate publication-ready diagnostic figures from CPU experiment CSVs."""

from __future__ import annotations

import csv
import math
import os
import tempfile
from collections import defaultdict
from numbers import Integral
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _required_columns(path: Path, reader: csv.DictReader, required: set[str]) -> None:
    if reader.fieldnames is None:
        raise ValueError(f"{path}: missing CSV header")
    if len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValueError(f"{path}: duplicate CSV column names")
    missing = required.difference(reader.fieldnames)
    if missing:
        raise ValueError(f"{path}: missing required columns: {', '.join(sorted(missing))}")


def _row_seed(path: Path, row: dict, line_number: int) -> int:
    try:
        seed = int(row["seed"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}:{line_number}: seed must be an integer") from exc
    if seed < 0:
        raise ValueError(f"{path}:{line_number}: seed cannot be negative")
    return seed


def _finite_metric(path: Path, row: dict, field: str, line_number: int) -> float:
    try:
        value = float(row[field])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}:{line_number}: {field} must be numeric") from exc
    if not math.isfinite(value):
        raise ValueError(f"{path}:{line_number}: {field} must be finite")
    return value


def _save_figure(fig, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.stem}.", suffix=".png", dir=output.parent
    )
    os.close(descriptor)
    try:
        fig.savefig(temporary_name, format="png", dpi=180)
        with open(temporary_name, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary_name, output)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    finally:
        plt.close(fig)


def _require_balanced_seeds(path: Path, operator_seeds: dict[str, set[int]]) -> None:
    if not operator_seeds:
        raise ValueError(f"{path}: CSV contains no data rows")
    expected = next(iter(operator_seeds.values()))
    for operator, seeds in operator_seeds.items():
        if seeds != expected:
            raise ValueError(f"{path}: operator {operator!r} has an unbalanced seed set")


def operator_improvement(csv_path: Path, output: Path) -> None:
    grouped = defaultdict(list)
    operator_seeds: dict[str, set[int]] = defaultdict(set)
    seen_pairs = set()
    family_by_operator = {}
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        _required_columns(csv_path, reader, {"seed", "family", "operator", "improvement"})
        for line_number, row in enumerate(reader, start=2):
            if None in row or any(row.get(name) is None for name in ("seed", "family", "operator", "improvement")):
                raise ValueError(f"{csv_path}:{line_number}: malformed CSV row")
            seed = _row_seed(csv_path, row, line_number)
            family = row["family"]
            operator = row["operator"]
            if family not in {"mutation", "crossover"} or not operator:
                raise ValueError(f"{csv_path}:{line_number}: invalid operator family or name")
            if operator in family_by_operator and family_by_operator[operator] != family:
                raise ValueError(f"{csv_path}:{line_number}: operator {operator!r} appears in multiple families")
            family_by_operator[operator] = family
            pair = (seed, operator)
            if pair in seen_pairs:
                raise ValueError(f"{csv_path}:{line_number}: duplicate seed/operator pair {pair!r}")
            seen_pairs.add(pair)
            operator_seeds[operator].add(seed)
            improvement = _finite_metric(csv_path, row, "improvement", line_number)
            grouped[f"{family}\n{operator}"].append(improvement)
    _require_balanced_seeds(csv_path, operator_seeds)
    labels = list(grouped)
    means = [np.mean(grouped[label]) for label in labels]
    errors = [np.std(grouped[label]) for label in labels]
    order = np.argsort(means)
    fig, axis = plt.subplots(figsize=(10, 6))
    axis.barh(np.array(labels)[order], np.array(means)[order], xerr=np.array(errors)[order], color="#315f8c", alpha=0.9)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlabel("Mean synthetic target-distance improvement")
    axis.set_title("Fixed LoRA operator diagnostic")
    fig.tight_layout()
    _save_figure(fig, output)


def basis_difference(csv_path: Path, output: Path) -> None:
    grouped = defaultdict(list)
    operator_seeds: dict[str, set[int]] = defaultdict(set)
    seen_pairs = set()
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        _required_columns(csv_path, reader, {"seed", "operator", "effective_difference"})
        for line_number, row in enumerate(reader, start=2):
            if None in row or any(row.get(name) is None for name in ("seed", "operator", "effective_difference")):
                raise ValueError(f"{csv_path}:{line_number}: malformed CSV row")
            seed = _row_seed(csv_path, row, line_number)
            operator = row["operator"]
            if not operator:
                raise ValueError(f"{csv_path}:{line_number}: operator name cannot be empty")
            pair = (seed, operator)
            if pair in seen_pairs:
                raise ValueError(f"{csv_path}:{line_number}: duplicate seed/operator pair {pair!r}")
            seen_pairs.add(pair)
            operator_seeds[operator].add(seed)
            difference = _finite_metric(csv_path, row, "effective_difference", line_number)
            if difference < 0:
                raise ValueError(f"{csv_path}:{line_number}: effective_difference cannot be negative")
            grouped[operator].append(difference)
    _require_balanced_seeds(csv_path, operator_seeds)
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.boxplot([grouped[name] for name in grouped], tick_labels=list(grouped), showfliers=False)
    axis.set_yscale("log")
    axis.set_ylabel("Effective offspring difference after basis change")
    axis.set_title("LoRA crossover basis sensitivity")
    fig.tight_layout()
    _save_figure(fig, output)


if __name__ == "__main__":
    project = Path(".")
    root = project / "experiments/results"
    out = project / "paper/figures"
    operator_improvement(root / "operator_benchmark.csv", out / "operator_improvement.png")
    basis_difference(root / "basis_invariance.csv", out / "basis_sensitivity.png")
    print(out)
