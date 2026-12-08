import tempfile
import unittest
from pathlib import Path

from src.genetic.lora import AdapterSpec, random_adapter
from src.teacher.controller import TeacherController, TeacherMemory, TeacherProposal
from src.teacher.sandbox import run_operator


class TeacherControllerTest(unittest.TestCase):
    def test_prompt_and_validation_are_persistent(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = TeacherMemory(Path(directory) / "memory.jsonl")
            proposal = TeacherProposal("scale A", "def operate(factors):\n    return {k: (a * 1.01, b) for k, (a, b) in factors.items()}")
            controller = TeacherController(memory, responder=lambda prompt: proposal, operator_runner=run_operator)
            prompt = controller.build_prompt(generation=2, diagnostics={"loss": 1.0}, failures=[{"kind": "timeout"}])
            self.assertIn('"generation": 2', prompt)
            adapter = random_adapter({"m": (4, 5)}, AdapterSpec(2, 4), seed=1)
            result = controller.validate(proposal, adapter.factors)
            self.assertTrue(result["valid"])
            restored = TeacherMemory(memory.path)
            restored.load()
            self.assertEqual(len(restored.entries), 1)

    def test_invalid_proposal_is_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = TeacherMemory(Path(directory) / "memory.jsonl")
            controller = TeacherController(memory, operator_runner=run_operator)
            proposal = TeacherProposal("bad", "def operate(factors):\n    return {}")
            adapter = random_adapter({"m": (4, 5)}, AdapterSpec(2, 4), seed=1)
            result = controller.validate(proposal, adapter.factors)
            self.assertFalse(result["valid"])
            self.assertIn("same module keys", result["error"])

    def test_wrong_factor_shapes_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = TeacherMemory(Path(directory) / "memory.jsonl")
            controller = TeacherController(memory, operator_runner=run_operator)
            proposal = TeacherProposal(
                "change factor rank",
                "def operate(factors):\n    return {k: (a[:1], b[:, :1]) for k, (a, b) in factors.items()}",
            )
            adapter = random_adapter({"m": (4, 5)}, AdapterSpec(2, 4), seed=1)
            result = controller.validate(proposal, adapter.factors)
            self.assertFalse(result["valid"])
            self.assertIn("factor shape", result["error"])

    def test_execution_fails_closed_without_isolated_runner(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = TeacherMemory(Path(directory) / "memory.jsonl")
            controller = TeacherController(memory)
            proposal = TeacherProposal(
                "should not execute",
                "def operate(factors):\n    raise RuntimeError('executed')",
            )
            adapter = random_adapter({"m": (4, 5)}, AdapterSpec(2, 4), seed=1)
            result = controller.validate(proposal, adapter.factors)
            self.assertFalse(result["valid"])
            self.assertIn("execution disabled", result["error"])

