"""Provider-neutral teacher controller and persistent experiment memory."""

from __future__ import annotations

import json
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

    def load(self) -> None:
        if self.path.exists():
            self.entries = [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def append(self, entry: Mapping[str, object]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.entries.append(dict(entry))
        with self.path.open("a") as handle:
            handle.write(json.dumps(dict(entry), sort_keys=True) + "\n")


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
