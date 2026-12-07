"""Provider-neutral teacher controller and persistent experiment memory."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Mapping

import numpy as np

from .sandbox import run_operator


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
    """Coordinates prompts and operator validation without assuming an API vendor."""

    def __init__(self, memory: TeacherMemory, responder: Callable[[str], TeacherProposal] | None = None):
        self.memory = memory
        self.memory.load()
        self.responder = responder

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
            output = run_operator(proposal.operator_source, factors)
            result.update({"valid": True, "modules": sorted(output), "shapes": {name: [list(a.shape), list(b.shape)] for name, (a, b) in output.items()}})
        except Exception as exc:
            result["error"] = str(exc)
        self.memory.append({"proposal": asdict(proposal), "validation": result})
        return result
