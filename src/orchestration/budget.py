"""Explicit accounting for compute-matched comparisons."""

from __future__ import annotations

from dataclasses import asdict, dataclass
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
        for name, amount in increments.items():
            if not hasattr(self, name):
                raise KeyError(name)
            if amount < 0:
                raise ValueError("budget increments cannot be negative")
            setattr(self, name, getattr(self, name) + amount)

    def exceeds(self, limits: Dict[str, int | float]) -> bool:
        return any(getattr(self, name) > limit for name, limit in limits.items())

    def to_dict(self) -> dict:
        return asdict(self)
