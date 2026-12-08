"""Build machine-readable CPU result tables from the tracked experiment CSVs."""
from __future__ import annotations

import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.statistics.bootstrap import bootstrap_mean_ci  # noqa: E402

OUT = Path(__file__).resolve().parent / "tables" / "cpu_operator_results.csv"
FIELDS = [
    "experiment", "family", "operator", "seeds", "mean_improvement",
    "ci95_low", "ci95_high", "sd_improvement", "positive_seed_rate",
    "mean_retention", "mean_time_seconds", "invariance_mean_difference",
    "invariance_median_difference", "invariance_max_difference", "interpretation",
]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def build() -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in read_rows(ROOT / "experiments/results/operator_benchmark.csv"):
        grouped[row["operator"]].append(row)

    output: list[dict[str, object]] = []
    for index, (operator, rows) in enumerate(grouped.items()):
        improvements = [float(row["improvement"]) for row in rows]
        mean, low, high = bootstrap_mean_ci(improvements, seed=2026 + index, samples=5000)
        output.append({
            "experiment": "synthetic_tensor",
            "family": rows[0]["family"],
            "operator": operator,
            "seeds": len(rows),
            "mean_improvement": mean,
            "ci95_low": low,
            "ci95_high": high,
            "sd_improvement": statistics.stdev(improvements) if len(improvements) > 1 else 0.0,
            "positive_seed_rate": sum(value > 0 for value in improvements) / len(improvements),
            "mean_retention": statistics.mean(float(row["retention"]) for row in rows),
            "mean_time_seconds": statistics.mean(float(row["elapsed_seconds"]) for row in rows),
            "invariance_mean_difference": "",
            "invariance_median_difference": "",
            "invariance_max_difference": "",
            "interpretation": "synthetic tensor-space metric only",
        })

    invariant: dict[str, list[float]] = defaultdict(list)
    for row in read_rows(ROOT / "experiments/results/basis_invariance.csv"):
        invariant[row["operator"]].append(float(row["effective_difference"]))
    for operator, values in invariant.items():
        output.append({
            "experiment": "basis_invariance",
            "family": "crossover",
            "operator": operator,
            "seeds": len(values),
            "mean_improvement": "",
            "ci95_low": "",
            "ci95_high": "",
            "sd_improvement": "",
            "positive_seed_rate": "",
            "mean_retention": "",
            "mean_time_seconds": "",
            "invariance_mean_difference": statistics.mean(values),
            "invariance_median_difference": statistics.median(values),
            "invariance_max_difference": max(values),
            "interpretation": "effective offspring difference under equivalent factor bases",
        })
    return output


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = build()
    with OUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(OUT)


if __name__ == "__main__":
    main()
