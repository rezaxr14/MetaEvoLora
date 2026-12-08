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
TEX_OUT = Path(__file__).resolve().parent / "tables" / "cpu_operator_table.tex"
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


def _latex_sci(value: float) -> str:
    mantissa, exponent = f"{value:.5e}".split("e")
    return f"{mantissa}\\times10^{{{int(exponent)}}}"


def build_latex_table(rows: list[dict[str, object]]) -> str:
    labels = {
        "gaussian": "Gaussian",
        "layer_selective": "Layer-selective",
        "component_masking": "Component masking",
        "svd_singular_value": "SVD singular value",
        "subspace_rotation": "Subspace rotation",
        "adaptive_magnitude": "Adaptive magnitude",
        "factor_interpolation": "Factor interpolation",
        "module_selective": "Module selective",
        "effective_interpolation": "Effective interpolation",
        "svd_subspace": "SVD subspace",
        "dare_merge": "DARE merge",
        "extrapolative": "Extrapolative",
    }
    tensor_rows = [row for row in rows if row["experiment"] == "synthetic_tensor"]
    if not tensor_rows:
        raise ValueError("no synthetic tensor results available for the manuscript table")
    seed_count = min(int(row["seeds"]) for row in tensor_rows)
    header = "Operator & Family & Seeds & Mean change & 95\\% interval & Positive & Retention " + r"\tabularnewline"
    lines = [
        r"\begin{longtable}{p{2.25cm}p{1.25cm}r r p{3.5cm} c r}",
        rf"\caption{{All fixed operators in the synthetic {seed_count}-seed target-distance benchmark. Positive improvement is better for this synthetic objective. Intervals are percentile bootstrap 95\% intervals over seeds and are unadjusted. Retention is normalized distance from the parent, not retained model capability.}}\label{{tab:cpu}}\tabularnewline",
        r"\toprule",
        header,
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        header,
        r"\midrule",
        r"\endhead",
    ]
    for row in tensor_rows:
        operator = str(row["operator"])
        if operator not in labels:
            raise ValueError(f"unknown operator {operator!r} in CPU table")
        mean = _latex_sci(float(row["mean_improvement"]))
        low = _latex_sci(float(row["ci95_low"]))
        high = _latex_sci(float(row["ci95_high"]))
        family = str(row["family"]).title()
        positive = f"{float(row['positive_seed_rate']) * 100:.0f}\\%"
        retention = f"{float(row['mean_retention']):.6f}"
        line = (
            f"{labels[operator]} & {family} & {int(row['seeds'])} & ${mean}$ "
            f"& $[{low},{high}]$ & {positive} & {retention} " + r"\tabularnewline"
        )
        lines.append(line)
    lines.extend([r"\bottomrule", r"\end{longtable}"])
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = build()
    with OUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    TEX_OUT.write_text(build_latex_table(rows), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
