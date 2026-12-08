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
CONDITION_OUT = Path(__file__).resolve().parent / "tables" / "basis_condition_results.csv"
CONDITION_TEX_OUT = Path(__file__).resolve().parent / "tables" / "basis_condition_table.tex"
CONDITIONS = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
CONDITION_OPERATORS = ["factor_interpolation", "effective_interpolation", "svd_subspace"]
CONDITION_FIELDS = [
    "condition_number", "operator", "seeds", "mean_relative_difference",
    "ci95_low", "ci95_high", "median_relative_difference",
    "max_relative_difference", "mean_parent_factor_error",
]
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


def build_condition_summary() -> list[dict[str, object]]:
    path = ROOT / "experiments/results/basis_condition_sweep.csv"
    rows = read_rows(
        path,
        {
            "seed", "condition_number", "operator", "effective_difference",
            "relative_difference", "parent_factor_error", "direct_norm",
        },
    )
    values: dict[tuple[float, str], list[dict[str, float | int]]] = defaultdict(list)
    seeds_by_cell: dict[tuple[float, str], set[int]] = defaultdict(set)
    parent_errors: dict[tuple[float, int], float] = {}
    seen = set()
    for line_number, row in enumerate(rows, start=2):
        seed = _seed(row, path, line_number)
        condition = _metric(row, "condition_number", path, line_number)
        operator = row["operator"]
        if condition not in CONDITIONS or operator not in CONDITION_OPERATORS:
            raise ValueError(f"{path}:{line_number}: unknown condition number or operator")
        key = (condition, operator)
        pair = (condition, seed, operator)
        if pair in seen:
            raise ValueError(f"{path}:{line_number}: duplicate condition/seed/operator row")
        seen.add(pair)
        effective_difference = _metric(row, "effective_difference", path, line_number)
        relative_difference = _metric(row, "relative_difference", path, line_number)
        parent_error = _metric(row, "parent_factor_error", path, line_number)
        direct_norm = _metric(row, "direct_norm", path, line_number)
        if min(effective_difference, relative_difference, parent_error, direct_norm) < 0:
            raise ValueError(f"{path}:{line_number}: differences and norms cannot be negative")
        expected_relative = effective_difference / (direct_norm + 1e-12)
        if not math.isclose(relative_difference, expected_relative, rel_tol=1e-10, abs_tol=1e-15):
            raise ValueError(f"{path}:{line_number}: relative difference is inconsistent")
        parent_key = (condition, seed)
        if parent_key in parent_errors and not math.isclose(
            parent_errors[parent_key], parent_error, rel_tol=1e-12, abs_tol=1e-15
        ):
            raise ValueError(f"{path}:{line_number}: parent reconstruction error differs by operator")
        parent_errors[parent_key] = parent_error
        values[key].append({
            "seed": seed,
            "relative_difference": relative_difference,
            "parent_factor_error": parent_error,
        })
        seeds_by_cell[key].add(seed)

    expected_keys = {(condition, operator) for condition in CONDITIONS for operator in CONDITION_OPERATORS}
    if set(values) != expected_keys:
        raise ValueError(f"{path}: missing condition/operator combinations")
    expected_seeds = seeds_by_cell[next(iter(expected_keys))]
    if not expected_seeds or any(seeds_by_cell[key] != expected_seeds for key in expected_keys):
        raise ValueError(f"{path}: condition/operator cells do not share the same non-empty seed set")

    summary = []
    for condition_index, condition in enumerate(CONDITIONS):
        for operator_index, operator in enumerate(CONDITION_OPERATORS):
            cell = values[(condition, operator)]
            measurements = [row["relative_difference"] for row in cell]
            mean, low, high = bootstrap_mean_ci(
                measurements,
                seed=73000 + condition_index * len(CONDITION_OPERATORS) + operator_index,
                samples=5000,
            )
            summary.append({
                "condition_number": condition,
                "operator": operator,
                "seeds": len(cell),
                "mean_relative_difference": mean,
                "ci95_low": low,
                "ci95_high": high,
                "median_relative_difference": statistics.median(measurements),
                "max_relative_difference": max(measurements),
                "mean_parent_factor_error": statistics.mean(
                    row["parent_factor_error"] for row in cell
                ),
            })
    return summary


def build_condition_latex(rows: list[dict[str, object]]) -> str:
    if not rows:
        raise ValueError("no basis-condition results available for the manuscript table")
    seed_counts = {int(row["seeds"]) for row in rows}
    if len(seed_counts) != 1:
        raise ValueError("basis-condition table must have balanced seed counts")
    seeds = next(iter(seed_counts))
    labels = {
        "factor_interpolation": "Factor interpolation",
        "effective_interpolation": "Effective interpolation",
        "svd_subspace": "SVD subspace",
    }
    lines = [
        r"\begingroup\small",
        r"\begin{longtable}{r p{2.6cm} r r p{3.2cm} r}",
        rf"\caption{{Relative effective-offspring difference under equivalent factor bases with condition numbers up to 100; {seeds} seeds per cell. Lower is more basis-stable. Intervals are unadjusted descriptive bootstrap 95\% intervals. Parent reconstruction error quantifies finite-precision error in the reparameterized inputs.}}\label{{tab:basis-condition}}\tabularnewline",
        r"\toprule",
        r"Condition & Operator & Seeds & Mean rel. diff. & Bootstrap 95\% interval & Parent error \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"Condition & Operator & Seeds & Mean rel. diff. & Bootstrap 95\% interval & Parent error \\",
        r"\midrule",
        r"\endhead",
    ]
    for row in rows:
        operator = str(row["operator"])
        if operator not in labels:
            raise ValueError(f"unknown operator {operator!r} in basis-condition table")
        condition = f"{float(row['condition_number']):g}"
        mean = _latex_sci(float(row["mean_relative_difference"]), significant=3)
        low = _latex_sci(float(row["ci95_low"]), significant=3)
        high = _latex_sci(float(row["ci95_high"]), significant=3)
        parent_error = _latex_sci(float(row["mean_parent_factor_error"]), significant=3)
        lines.append(
            f"{condition} & {labels[operator]} & {int(row['seeds'])} & ${mean}$ "
            f"& $[{low},{high}]$ & ${parent_error}$ " + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{longtable}", r"\endgroup"])
    return "\n".join(lines) + "\n"


def _latex_sci(value: float, significant: int = 5) -> str:
    mantissa, exponent = f"{value:.{significant}e}".split("e")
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
        r"\begingroup\small",
        r"\begin{longtable}{p{2.2cm}p{1.1cm}r r p{3.25cm} c r}",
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
    lines.extend([r"\bottomrule", r"\end{longtable}", r"\endgroup"])
    return "\n".join(lines) + "\n"


def main() -> None:
    rows = build()
    condition_rows = build_condition_summary()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    from io import StringIO
    for path, fieldnames, table_rows in (
        (OUT, FIELDS, rows),
        (CONDITION_OUT, CONDITION_FIELDS, condition_rows),
    ):
        stream = StringIO(newline="")
        try:
            writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(table_rows)
            csv_text = stream.getvalue()
        finally:
            stream.close()
        _atomic_text(path, csv_text)
    _atomic_text(TEX_OUT, build_latex_table(rows))
    _atomic_text(CONDITION_TEX_OUT, build_condition_latex(condition_rows))
    print(OUT)


if __name__ == "__main__":
    main()
