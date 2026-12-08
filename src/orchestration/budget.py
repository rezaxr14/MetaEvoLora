"""Explicit accounting for compute-matched comparisons."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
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

    def add(self, **increments: int | float) -> None:
        field_names = {item.name for item in fields(self)}
        for name, amount in increments.items():
            if name not in field_names:
                raise KeyError(name)
            if isinstance(amount, bool) or not isinstance(amount, (int, float)):
                raise ValueError("budget increments must be numeric")
            if not math.isfinite(amount):
                raise ValueError("budget increments must be finite")
            if amount < 0:
                raise ValueError("budget increments cannot be negative")
        # Validate the complete update before mutating any counter.
        for name, amount in increments.items():
            setattr(self, name, getattr(self, name) + amount)

    def exceeds(self, limits: Dict[str, int | float]) -> bool:
        field_names = {item.name for item in fields(self)}
        for name, limit in limits.items():
            if name not in field_names:
                raise KeyError(name)
            if isinstance(limit, bool) or not isinstance(limit, (int, float)):
                raise ValueError("budget limits must be numeric")
            if not math.isfinite(limit):
                raise ValueError("budget limits must be finite")
            if limit < 0:
                raise ValueError("budget limits cannot be negative")
        return any(getattr(self, name) > limit for name, limit in limits.items())

    def to_dict(self) -> dict:
        return asdict(self)
