"""Structured agent interaction records suitable for fitness analysis."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class RolloutTrace:
    task_id: str
    model_revision: str
    events: list[dict] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)

    def record(self, kind: str, **payload: object) -> None:
        self.events.append({"timestamp": time.time(), "kind": kind, **payload})

    def finish(self, result: dict) -> None:
        self.record("verifier_result", **result)

    def to_dict(self) -> dict:
        return asdict(self)

    def write_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
