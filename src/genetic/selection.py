"""Population selection utilities with deterministic tie handling."""

from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Iterable, Mapping, Sequence


def _validate_objectives(objectives: Sequence[str]) -> tuple[str, ...]:
    values = tuple(objectives)
    if not values or any(not isinstance(name, str) or not name for name in values):
        raise ValueError("objectives must contain non-empty names")
    if len(set(values)) != len(values):
        raise ValueError("objectives must be unique")
    return values


def _validate_fitness(fitness: Mapping[str, float], objectives: Sequence[str]) -> None:
    if not isinstance(fitness, Mapping):
        raise ValueError("each record must contain a fitness mapping")
    for name in objectives:
        if name not in fitness:
            raise ValueError(f"fitness is missing objective {name}")
        value = fitness[name]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"fitness objective {name} must be finite and numeric")


def _validate_records(records: Sequence[Mapping], objectives: Sequence[str]) -> tuple[str, ...]:
    names = _validate_objectives(objectives)
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("population records must be mappings")
        if "fitness" not in record:
            raise ValueError("each population record must contain fitness")
        _validate_fitness(record["fitness"], names)
    return names


def dominates(left: Mapping[str, float], right: Mapping[str, float], objectives: Sequence[str]) -> bool:
    objectives = _validate_objectives(objectives)
    _validate_fitness(left, objectives)
    _validate_fitness(right, objectives)
    values_left = [left[name] for name in objectives]
    values_right = [right[name] for name in objectives]
    return all(a >= b for a, b in zip(values_left, values_right)) and any(a > b for a, b in zip(values_left, values_right))


def pareto_front(records: Sequence[Mapping], objectives: Sequence[str]) -> list[Mapping]:
    objectives = _validate_records(records, objectives)
    return [record for i, record in enumerate(records) if not any(dominates(other["fitness"], record["fitness"], objectives) for j, other in enumerate(records) if i != j)]


def crowding_distance(front: Sequence[Mapping], objectives: Sequence[str]) -> dict[int, float]:
    objectives = _validate_records(front, objectives)
    distances = {id(record): 0.0 for record in front}
    if len(front) <= 2:
        return {id(record): float("inf") for record in front}
    for objective in objectives:
        ordered = sorted(front, key=lambda record: record["fitness"][objective])
        low = ordered[0]["fitness"][objective]
        high = ordered[-1]["fitness"][objective]
        distances[id(ordered[0])] = float("inf")
        distances[id(ordered[-1])] = float("inf")
        span = high - low
        if span == 0:
            continue
        for index in range(1, len(ordered) - 1):
            if distances[id(ordered[index])] != float("inf"):
                distances[id(ordered[index])] += (ordered[index + 1]["fitness"][objective] - ordered[index - 1]["fitness"][objective]) / span
    return distances


def nsga2_select(records: Sequence[Mapping], size: int, objectives: Sequence[str]) -> list[Mapping]:
    if isinstance(size, bool) or not isinstance(size, Integral) or size < 1:
        raise ValueError("size must be a positive integer")
    objectives = _validate_records(records, objectives)
    remaining = list(records)
    selected: list[Mapping] = []
    while remaining and len(selected) < size:
        front = pareto_front(remaining, objectives)
        if len(selected) + len(front) <= size:
            selected.extend(front)
        else:
            distances = crowding_distance(front, objectives)
            positions = {id(record): index for index, record in enumerate(front)}
            selected.extend(sorted(
                front,
                key=lambda record: (
                    -distances[id(record)],
                    record.get("seed") if isinstance(record.get("seed"), Integral) else positions[id(record)],
                ),
            )[: size - len(selected)])
        chosen_ids = {id(record) for record in front}
        remaining = [record for record in remaining if id(record) not in chosen_ids]
    return selected
