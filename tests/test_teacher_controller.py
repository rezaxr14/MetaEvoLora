import tempfile
import unittest
from pathlib import Path

from metaevolora.src.genetic.lora import AdapterSpec, random_adapter
from metaevolora.src.teacher.controller import TeacherController, TeacherMemory, TeacherProposal


class TeacherControllerTest(unittest.TestCase):
    def test_prompt_and_validation_are_persistent(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = TeacherMemory(Path(directory) / "memory.jsonl")
            proposal = TeacherProposal("scale A", "def operate(factors):\n    return {k: (a * 1.01, b) for k, (a, b) in factors.items()}")
            controller = TeacherController(memory, responder=lambda prompt: proposal)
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
            controller = TeacherController(memory)
            proposal = TeacherProposal("bad", "def operate(factors):\n    return {}")
            adapter = random_adapter({"m": (4, 5)}, AdapterSpec(2, 4), seed=1)
            result = controller.validate(proposal, adapter.factors)
            self.assertFalse(result["valid"])
            self.assertIn("same module keys", result["error"])

