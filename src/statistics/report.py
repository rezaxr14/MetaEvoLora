"""Turn a runner JSON result into a compact reproducibility report."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from numbers import Integral, Real
from pathlib import Path

from .bootstrap import bootstrap_mean_ci


def _require_non_negative_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return int(value)


def _require_finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite and numeric")
    return float(value)


def summarize(path: Path) -> str:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON result") from exc
    if not isinstance(result, dict):
        raise ValueError(f"{path}: result must be a JSON object")
    config = result.get("config")
    if not isinstance(config, dict):
        raise ValueError(f"{path}: config must be an object")
    generations = _require_non_negative_integer(config.get("generations"), "config.generations")
    if generations < 1:
        raise ValueError("config.generations must be positive")
    population_size = _require_non_negative_integer(config.get("population_size"), "config.population_size")
    if population_size < 1:
        raise ValueError("config.population_size must be positive")
    seed = _require_non_negative_integer(config.get("seed"), "config.seed")
    scores = result.get("scores", [])
    if not isinstance(scores, list):
        raise ValueError("scores must be a list")
    scores = [_require_finite_number(value, f"scores[{index}]") for index, value in enumerate(scores)]
    events = result.get("events", [])
    if not isinstance(events, list):
        raise ValueError("events must be a list")
    normalized_events = []
    run_notes = []
    for index, event in enumerate(events):
        location = f"events[{index}]"
        if not isinstance(event, dict):
            raise ValueError(f"{location} must be an object")
        generation = _require_non_negative_integer(event.get("generation"), f"{location}.generation")
        scoring_fields = {"best_score", "survivor_seeds", "operators"}
        if not scoring_fields.intersection(event):
            event_name = event.get("event")
            if not isinstance(event_name, str) or not event_name:
                raise ValueError(f"{location} has no score fields or event name")
            run_notes.append((generation, event_name, str(event.get("rng_policy", ""))))
            continue
        if not scoring_fields.issubset(event):
            raise ValueError(f"{location} has incomplete score fields")
        best_score = _require_finite_number(event.get("best_score"), f"{location}.best_score")
        survivors = event.get("survivor_seeds")
        operators = event.get("operators")
        if not isinstance(survivors, list) or any(
            isinstance(value, bool) or not isinstance(value, Integral) or value < 0 for value in survivors
        ):
            raise ValueError(f"{location}.survivor_seeds must be a list of non-negative integers")
        if not isinstance(operators, list) or any(not isinstance(value, str) for value in operators):
            raise ValueError(f"{location}.operators must be a list of strings")
        normalized_events.append((generation, best_score, survivors, operators))
    if scores:
        mean, low, high = bootstrap_mean_ci(scores, seed=seed)
        interval = f"{mean:.6f} [{low:.6f}, {high:.6f}]"
        best = f"{max(scores):.6f}"
    else:
        interval = "no scores"
        best = "n/a"
    lines = [
        "# Synthetic pilot report",
        "",
        f"- Input: `{path}`",
        f"- Generations: {generations}",
        f"- Population size: {population_size}",
        f"- Seed: {seed}",
        f"- Mean score with bootstrap interval: {interval}",
        f"- Best observed score: {best}",
        "",
        "## Generation events",
        "",
        "| Generation | Best score | Survivors | Operators |",
        "|---:|---:|---|---|",
    ]
    for generation, best_score, survivors, operators in normalized_events:
        safe_operators = [value.replace("|", "\\|").replace("\n", " ") for value in operators]
        lines.append(f"| {generation} | {best_score:.6f} | {', '.join(map(str, survivors))} | {', '.join(safe_operators)} |")
    if run_notes:
        lines.extend(["", "## Run notes", ""])
        for generation, event_name, detail in run_notes:
            safe_name = event_name.replace("|", "\\|").replace("\n", " ")
            safe_detail = detail.replace("|", "\\|").replace("\n", " ")
            suffix = f": {safe_detail}" if safe_detail else ""
            lines.append(f"- Generation {generation}: `{safe_name}`{suffix}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = summarize(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{args.output.name}.", suffix=".tmp", dir=args.output.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(report)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, args.output)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
