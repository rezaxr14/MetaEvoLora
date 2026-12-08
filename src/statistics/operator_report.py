"""Render uncertainty summaries for the synthetic fixed-operator benchmark."""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

from .bootstrap import bootstrap_mean_ci, paired_bootstrap


def render(path: Path, *, bootstrap_samples: int = 5000, seed: int = 2026) -> str:
    grouped: dict[str, list[dict[str, float | str]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            grouped[row["operator"]].append(
                {
                    "seed": int(row["seed"]),
                    "family": row["family"],
                    "improvement": float(row["improvement"]),
                    "retention": float(row["retention"]),
                    "elapsed_seconds": float(row["elapsed_seconds"]),
                }
            )
    if not grouped:
        raise ValueError("benchmark CSV contains no operator rows")

    summaries = []
    for index, (operator, rows) in enumerate(grouped.items()):
        improvements = [float(row["improvement"]) for row in rows]
        mean, low, high = bootstrap_mean_ci(
            improvements, seed=seed + index, samples=bootstrap_samples
        )
    by_seed_and_operator = {
        (int(row["seed"]), operator): float(row["improvement"])
        for operator, rows in grouped.items()
        for row in rows
    }
    baselines = {"crossover": "factor_interpolation", "mutation": "gaussian"}
    paired_summaries = []
    for family, baseline in baselines.items():
        family_operators = [
            operator
            for operator, rows in grouped.items()
            if rows[0]["family"] == family
        ]
        for operator in family_operators:
            shared_seeds = sorted(
                common_seed
                for common_seed, candidate in by_seed_and_operator
                if candidate == operator and (common_seed, baseline) in by_seed_and_operator
            )
            if not shared_seeds:
                continue
            mean, low, high = paired_bootstrap(
                [by_seed_and_operator[(common_seed, operator)] for common_seed in shared_seeds],
                [by_seed_and_operator[(common_seed, baseline)] for common_seed in shared_seeds],
                seed=seed + len(paired_summaries),
                samples=bootstrap_samples,
            )
            paired_summaries.append(
                {
                    "family": family,
                    "operator": operator,
                    "baseline": baseline,
                    "n": len(shared_seeds),
                    "mean": mean,
                    "low": low,
                    "high": high,
                }
            )
        summaries.append(
            {
                "family": str(rows[0]["family"]),
                "operator": operator,
                "mean": mean,
                "low": low,
                "high": high,
                "sd": statistics.stdev(improvements) if len(improvements) > 1 else 0.0,
                "positive": sum(value > 0 for value in improvements) / len(improvements),
                "retention": statistics.mean(float(row["retention"]) for row in rows),
                "time": statistics.mean(float(row["elapsed_seconds"]) for row in rows),
                "n": len(rows),
            }
        )
    summaries.sort(key=lambda row: (-float(row["mean"]), str(row["operator"])))

    lines = [
        "# Fixed operator CPU benchmark",
        "",
        "This diagnostic uses synthetic low-rank target updates and measures tensor-space behavior only. It does not measure language-model or coding-agent performance.",
        "",
        f"Improvement intervals are percentile bootstrap 95% confidence intervals over seeds ({bootstrap_samples} resamples, base seed {seed}). Intervals are descriptive and are not adjusted for testing multiple operators.",
        "",
        "| Family | Operator | Seeds | Mean improvement | 95% bootstrap CI | SD | Positive seeds | Mean retention | Mean time (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            "| {family} | {operator} | {n} | {mean:.6g} | [{low:.6g}, {high:.6g}] | {sd:.6g} | {positive:.0%} | {retention:.6f} | {time:.6g} |".format(
                **row
            )
        )
    lines.append("")
    lines.append(
        "Positive-seed rate is the fraction of seeds with improvement greater than zero. Retention is the benchmark's normalized parent-distance score; it is not a measure of useful model knowledge."
    )
    lines.extend(
        [
            "",
            "## Paired comparisons within operator families",
            "",
            "Differences are candidate minus baseline improvement, paired by seed. Intervals are descriptive and are not adjusted for multiple comparisons.",
            "",
            "| Family | Operator | Baseline | Paired seeds | Mean difference | 95% paired bootstrap CI |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for row in paired_summaries:
        lines.append(
            "| {family} | {operator} | {baseline} | {n} | {mean:.6g} | [{low:.6g}, {high:.6g}] |".format(
                **row
            )
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="operator benchmark CSV")
    parser.add_argument("output", type=Path, help="Markdown report path")
    args = parser.parse_args()
    report = render(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
