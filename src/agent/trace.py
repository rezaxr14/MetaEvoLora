"""Structured agent interaction records suitable for fitness analysis."""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Mapping


@dataclass
class RolloutTrace:
    task_id: str
    model_revision: str
    events: list[dict] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)

    def record(self, kind: str, **payload: object) -> None:
        if not isinstance(kind, str) or not kind:
            raise ValueError("event kind must be a non-empty string")
        if {"kind", "timestamp"} & payload.keys():
            raise ValueError("event payload cannot override reserved fields")
        self.events.append({"timestamp": time.time(), "kind": kind, **payload})

    def finish(self, result: Mapping[str, object]) -> None:
        if not isinstance(result, Mapping):
            raise ValueError("verifier result must be a mapping")
        self.record("verifier_result", **result)

    def to_dict(self) -> dict:
        return asdict(self)

    def write_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, allow_nan=False)
        descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, path)
        except BaseException:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise
