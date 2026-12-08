"""Explicit accounting for compute-matched comparisons."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from numbers import Integral, Real
from typing import Dict


@dataclass
class ExperimentBudget:
    candidate_adapters: int = 0
    environment_rollouts: int = 0
    training_tokens: int = 0
    optimizer_updates: int = 0
    gpu_hours: float = 0.0
    teacher_api_calls: int = 0
    teacher_tokens: int = 0
    evaluation_episodes: int = 0

    def __post_init__(self) -> None:
        for item in fields(self):
            self._validate_value(item.name, getattr(self, item.name), "budget values")

    @staticmethod
    def _validate_value(name: str, value: object, label: str) -> None:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{label} must be numeric")
        if not math.isfinite(value):
            raise ValueError(f"{label} must be finite")
        if value < 0:
            raise ValueError(f"{label} cannot be negative")
        if name != "gpu_hours" and not isinstance(value, Integral):
            raise ValueError(f"{name} must be a whole-number count")

    def add(self, **increments: int | float) -> None:
        field_names = {item.name for item in fields(self)}
        for name, amount in increments.items():
            if name not in field_names:
                raise KeyError(name)
            self._validate_value(name, amount, "budget increments")
        # Validate the complete update before mutating any counter.
        for name, amount in increments.items():
            setattr(self, name, getattr(self, name) + amount)

    def exceeds(self, limits: Dict[str, int | float]) -> bool:
        field_names = {item.name for item in fields(self)}
        for name, limit in limits.items():
            if name not in field_names:
                raise KeyError(name)
            self._validate_value(name, limit, "budget limits")
        return any(getattr(self, name) > limit for name, limit in limits.items())

    def to_dict(self) -> dict:
        return asdict(self)
