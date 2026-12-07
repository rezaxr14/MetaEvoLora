"""Turn a runner JSON result into a compact reproducibility report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .bootstrap import bootstrap_mean_ci


def summarize(path: Path) -> str:
    result = json.loads(path.read_text())
    scores = result.get("scores", [])
    if scores:
        mean, low, high = bootstrap_mean_ci(scores, seed=result["config"]["seed"])
        interval = f"{mean:.6f} [{low:.6f}, {high:.6f}]"
        best = f"{max(scores):.6f}"
    else:
        interval = "no scores"
        best = "n/a"
    lines = [
        "# Synthetic pilot report",
        "",
        f"- Input: `{path}`",
        f"- Generations: {result['config']['generations']}",
        f"- Population size: {result['config']['population_size']}",
        f"- Seed: {result['config']['seed']}",
        f"- Mean score with bootstrap interval: {interval}",
        f"- Best observed score: {best}",
        "",
        "## Generation events",
        "",
        "| Generation | Best score | Survivors | Operators |",
        "|---:|---:|---|---|",
    ]
    for event in result.get("events", []):
        lines.append(f"| {event['generation']} | {event['best_score']:.6f} | {', '.join(map(str, event['survivor_seeds']))} | {', '.join(event['operators'])} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(summarize(args.input))
