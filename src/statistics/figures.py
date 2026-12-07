"""Generate publication-ready diagnostic figures from CPU experiment CSVs."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def operator_improvement(csv_path: Path, output: Path) -> None:
    grouped = defaultdict(list)
    with csv_path.open() as handle:
        for row in csv.DictReader(handle):
            grouped[f"{row['family']}\n{row['operator']}"] .append(float(row["improvement"]))
    labels = list(grouped)
    means = [np.mean(grouped[label]) for label in labels]
    errors = [np.std(grouped[label]) for label in labels]
    order = np.argsort(means)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(10, 6))
    axis.barh(np.array(labels)[order], np.array(means)[order], xerr=np.array(errors)[order], color="#315f8c", alpha=0.9)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlabel("Mean synthetic target-distance improvement")
    axis.set_title("Fixed LoRA operator diagnostic")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def basis_difference(csv_path: Path, output: Path) -> None:
    grouped = defaultdict(list)
    with csv_path.open() as handle:
        for row in csv.DictReader(handle):
            grouped[row["operator"]].append(float(row["effective_difference"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.boxplot([grouped[name] for name in grouped], tick_labels=list(grouped), showfliers=False)
    axis.set_yscale("log")
    axis.set_ylabel("Effective offspring difference after basis change")
    axis.set_title("LoRA crossover basis sensitivity")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    project = Path("metaevolora") if Path("metaevolora").exists() else Path(".")
    root = project / "experiments/results"
    out = project / "paper/figures"
    operator_improvement(root / "operator_benchmark.csv", out / "operator_improvement.png")
    basis_difference(root / "basis_invariance.csv", out / "basis_sensitivity.png")
    print(out)
