"""Population selection utilities with deterministic tie handling."""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence


def dominates(left: Mapping[str, float], right: Mapping[str, float], objectives: Sequence[str]) -> bool:
    values_left = [left[name] for name in objectives]
    values_right = [right[name] for name in objectives]
    return all(a >= b for a, b in zip(values_left, values_right)) and any(a > b for a, b in zip(values_left, values_right))


def pareto_front(records: Sequence[Mapping], objectives: Sequence[str]) -> list[Mapping]:
    return [record for i, record in enumerate(records) if not any(dominates(other["fitness"], record["fitness"], objectives) for j, other in enumerate(records) if i != j)]


def crowding_distance(front: Sequence[Mapping], objectives: Sequence[str]) -> dict[int, float]:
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
    if size < 1:
        raise ValueError("size must be positive")
    remaining = list(records)
    selected: list[Mapping] = []
    while remaining and len(selected) < size:
        front = pareto_front(remaining, objectives)
        if len(selected) + len(front) <= size:
            selected.extend(front)
        else:
            distances = crowding_distance(front, objectives)
            selected.extend(sorted(front, key=lambda record: (-distances[id(record)], record.get("seed", 0)))[: size - len(selected)])
        chosen_ids = {id(record) for record in front}
        remaining = [record for record in remaining if id(record) not in chosen_ids]
    return selected
