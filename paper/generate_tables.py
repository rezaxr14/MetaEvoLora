"""Build machine-readable CPU result tables from the tracked experiment CSVs."""
from __future__ import annotations

import csv
import math
import os
import statistics
import sys
import tempfile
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


def read_rows(path: Path, required: set[str]) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: missing CSV header")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"{path}: duplicate CSV column names")
        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"{path}: missing required columns: {', '.join(sorted(missing))}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: CSV contains no data rows")
    for line_number, row in enumerate(rows, start=2):
        if None in row or any(row.get(field) is None for field in required):
            raise ValueError(f"{path}:{line_number}: malformed CSV row")
    return rows


def _seed(row: dict[str, str], path: Path, line_number: int) -> int:
    try:
        value = int(row["seed"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}:{line_number}: seed must be an integer") from exc
    if value < 0:
        raise ValueError(f"{path}:{line_number}: seed cannot be negative")
    return value


def _metric(row: dict[str, str], field: str, path: Path, line_number: int) -> float:
    try:
        value = float(row[field])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}:{line_number}: {field} must be numeric") from exc
    if not math.isfinite(value):
        raise ValueError(f"{path}:{line_number}: {field} must be finite")
    return value


def _require_balanced_seeds(path: Path, seeds_by_operator: dict[str, set[int]]) -> None:
    if not seeds_by_operator:
        raise ValueError(f"{path}: no operator rows found")
    expected = next(iter(seeds_by_operator.values()))
    for operator, seeds in seeds_by_operator.items():
        if seeds != expected:
            raise ValueError(f"{path}: operator {operator!r} has an unbalanced seed set")


def _atomic_text(path: Path, contents: str) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def build() -> list[dict[str, object]]:
    benchmark_path = ROOT / "experiments/results/operator_benchmark.csv"
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    benchmark_rows = read_rows(
        benchmark_path,
        {"seed", "family", "operator", "parent_error", "child_error", "improvement", "retention", "elapsed_seconds"},
    )
    seen_pairs = set()
    family_by_operator = {}
    seeds_by_operator: dict[str, set[int]] = defaultdict(set)
    for line_number, row in enumerate(benchmark_rows, start=2):
        seed = _seed(row, benchmark_path, line_number)
        family = row["family"]
        operator = row["operator"]
        if family not in {"mutation", "crossover"} or not operator:
            raise ValueError(f"{benchmark_path}:{line_number}: invalid operator family or name")
        if operator in family_by_operator and family_by_operator[operator] != family:
            raise ValueError(f"{benchmark_path}:{line_number}: operator {operator!r} appears in multiple families")
        family_by_operator[operator] = family
        pair = (seed, operator)
        if pair in seen_pairs:
            raise ValueError(f"{benchmark_path}:{line_number}: duplicate seed/operator pair {pair!r}")
        seen_pairs.add(pair)
        seeds_by_operator[operator].add(seed)
        parent_error = _metric(row, "parent_error", benchmark_path, line_number)
        child_error = _metric(row, "child_error", benchmark_path, line_number)
        improvement = _metric(row, "improvement", benchmark_path, line_number)
        _metric(row, "retention", benchmark_path, line_number)
        elapsed = _metric(row, "elapsed_seconds", benchmark_path, line_number)
        if parent_error < 0 or child_error < 0 or elapsed < 0:
            raise ValueError(f"{benchmark_path}:{line_number}: distances and runtime cannot be negative")
        if not math.isclose(improvement, parent_error - child_error, rel_tol=1e-10, abs_tol=1e-18):
            raise ValueError(f"{benchmark_path}:{line_number}: improvement does not match parent minus child error")
        grouped[operator].append(row)
    _require_balanced_seeds(benchmark_path, seeds_by_operator)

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

    invariance_path = ROOT / "experiments/results/basis_invariance.csv"
    invariant: dict[str, list[float]] = defaultdict(list)
    invariance_seeds: dict[str, set[int]] = defaultdict(set)
    seen_invariance = set()
    invariance_rows = read_rows(
        invariance_path, {"seed", "operator", "effective_difference", "direct_norm"}
    )
    for line_number, row in enumerate(invariance_rows, start=2):
        seed = _seed(row, invariance_path, line_number)
        operator = row["operator"]
        if not operator:
            raise ValueError(f"{invariance_path}:{line_number}: operator name cannot be empty")
        pair = (seed, operator)
        if pair in seen_invariance:
            raise ValueError(f"{invariance_path}:{line_number}: duplicate seed/operator pair {pair!r}")
        seen_invariance.add(pair)
        invariance_seeds[operator].add(seed)
        effective_difference = _metric(row, "effective_difference", invariance_path, line_number)
        direct_norm = _metric(row, "direct_norm", invariance_path, line_number)
        if effective_difference < 0 or direct_norm < 0:
            raise ValueError(f"{invariance_path}:{line_number}: differences and norms cannot be negative")
        invariant[operator].append(effective_difference)
    _require_balanced_seeds(invariance_path, invariance_seeds)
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
    rows = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    from io import StringIO
    stream = StringIO(newline="")
    try:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        csv_text = stream.getvalue()
    finally:
        stream.close()
    _atomic_text(OUT, csv_text)
    _atomic_text(TEX_OUT, build_latex_table(rows))
    print(OUT)


if __name__ == "__main__":
    main()
