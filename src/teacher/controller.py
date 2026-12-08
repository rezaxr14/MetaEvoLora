"""Provider-neutral teacher controller and persistent experiment memory."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Mapping

import numpy as np


@dataclass
class TeacherProposal:
    hypothesis: str
    operator_source: str
    operator_name: str = "teacher_generated"
    rationale: str = ""
    parent_policy: str = "top_fitness"


@dataclass
class TeacherMemory:
    path: Path
    entries: list[dict] = field(default_factory=list)
    _loaded: bool = field(default=False, init=False, repr=False)

    def load(self) -> None:
        if not self.path.exists():
            self.entries = []
            self._loaded = True
            return
        entries = []
        with self.path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{self.path}:{line_number}: invalid teacher-memory JSONL record"
                    ) from exc
                if not isinstance(entry, dict):
                    raise ValueError(
                        f"{self.path}:{line_number}: expected a JSON object, "
                        f"got {type(entry).__name__}"
                    )
                entries.append(entry)
        self.entries = entries
        self._loaded = True

    def append(self, entry: Mapping[str, object]) -> None:
        if not isinstance(entry, Mapping):
            raise TypeError("teacher-memory entry must be a mapping")
        if not self._loaded and not self.entries and self.path.exists():
            self.load()
        new_entry = dict(entry)
        serialized_entries = [
            json.dumps(item, sort_keys=True, allow_nan=False) for item in [*self.entries, new_entry]
        ]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary_path = Path(stream.name)
                stream.write("\n".join(serialized_entries) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, self.path)
            directory_fd = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
        self.entries.append(new_entry)
        self._loaded = True


class TeacherController:
    """Coordinate teacher prompts and isolated operator validation.

    Operator execution is disabled unless an executor is supplied. Production
    callers must use a process/container-isolated executor, not the in-process
    NumPy preflight helper.
    """

    def __init__(
        self,
        memory: TeacherMemory,
        responder: Callable[[str], TeacherProposal] | None = None,
        operator_runner: Callable[[str, Mapping[str, tuple[np.ndarray, np.ndarray]]], dict] | None = None,
    ):
        self.memory = memory
        self.memory.load()
        self.responder = responder
        # This must be a process/container-isolated implementation in production.
        self.operator_runner = operator_runner

    def build_prompt(self, *, generation: int, diagnostics: Mapping[str, object], failures: list[Mapping[str, object]]) -> str:
        context = {"generation": generation, "diagnostics": diagnostics, "failures": failures[-20:], "history": self.memory.entries[-20:]}
        return "You are designing a LoRA tensor evolutionary operator. Return an executable Python function named operate(factors). Do not use imports, filesystem, network, or hidden evaluation data. Preserve module keys and factor shapes.\n" + json.dumps(context, sort_keys=True, default=str)

    def propose(self, prompt: str) -> TeacherProposal:
        if self.responder is None:
            raise RuntimeError("no teacher responder configured")
        proposal = self.responder(prompt)
        if not isinstance(proposal, TeacherProposal):
            raise TypeError("responder must return TeacherProposal")
        return proposal

    def validate(self, proposal: TeacherProposal, factors: Mapping[str, tuple[np.ndarray, np.ndarray]]) -> dict:
        result = {"operator_name": proposal.operator_name, "hypothesis": proposal.hypothesis, "valid": False}
        try:
            if self.operator_runner is None:
                raise RuntimeError("operator execution disabled: configure an isolated operator runner")
            self._validate_factor_input(factors)
            describe_runner = getattr(self.operator_runner, "manifest", None)
            if callable(describe_runner):
                runner_manifest = describe_runner()
                if not isinstance(runner_manifest, Mapping):
                    raise TypeError("operator runner manifest must be a mapping")
                # Keep the experiment log JSON-safe and finite before running code.
                serialized_manifest = json.dumps(dict(runner_manifest), allow_nan=False)
                result["sandbox"] = json.loads(serialized_manifest)
            runner_input = {
                name: (np.array(a, copy=True), np.array(b, copy=True))
                for name, (a, b) in factors.items()
            }
            output = self.operator_runner(proposal.operator_source, runner_input)
            self._validate_runner_output(output, factors)
            result.update({"valid": True, "modules": sorted(output), "shapes": {name: [list(a.shape), list(b.shape)] for name, (a, b) in output.items()}})
        except Exception as exc:
            result["error"] = str(exc)
        self.memory.append({"proposal": asdict(proposal), "validation": result})
        return result

    @staticmethod
    def _validate_factor_input(
        factors: Mapping[str, tuple[np.ndarray, np.ndarray]],
    ) -> None:
        if not isinstance(factors, Mapping) or not factors:
            raise ValueError("operator input must be a non-empty factor mapping")
        expected_rank = None
        for name, pair in factors.items():
            if not isinstance(name, str) or not name:
                raise ValueError("operator input contains an invalid module name")
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f"invalid factor pair for {name}")
            a, b = pair
            if any(not isinstance(value, np.ndarray) for value in (a, b)):
                raise ValueError(f"factors must be NumPy arrays for {name}")
            if any(value.ndim != 2 or min(value.shape) < 1 for value in (a, b)):
                raise ValueError(f"factors must be non-empty matrices for {name}")
            if any(not np.issubdtype(value.dtype, np.floating) for value in (a, b)):
                raise ValueError(f"factors must use floating-point dtypes for {name}")
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError(f"non-finite factor value for {name}")
            rank = a.shape[0]
            if b.shape[1] != rank:
                raise ValueError(f"A/B rank mismatch for {name}")
            if expected_rank is not None and rank != expected_rank:
                raise ValueError("operator input modules must use one shared LoRA rank")
            expected_rank = rank

    @staticmethod
    def _validate_runner_output(
        output: object,
        expected: Mapping[str, tuple[np.ndarray, np.ndarray]],
    ) -> None:
        if not isinstance(output, Mapping) or set(output) != set(expected):
            raise ValueError("operator must return the same module keys")
        for name, factors in output.items():
            if not isinstance(factors, (tuple, list)) or len(factors) != 2:
                raise ValueError(f"invalid factor pair for {name}")
            for actual, reference in zip(factors, expected[name]):
                if not isinstance(actual, np.ndarray) or not np.issubdtype(actual.dtype, np.floating):
                    raise ValueError(f"invalid factor dtype for {name}")
                if actual.shape != reference.shape:
                    raise ValueError(f"invalid factor shape for {name}")
                if not np.isfinite(actual).all():
                    raise ValueError(f"non-finite factor value for {name}")
