import tempfile
import unittest
from pathlib import Path

from metaevolora.src.agent.trace import RolloutTrace
from metaevolora.src.evaluation.verifier import run_verifier


class VerifierTraceTest(unittest.TestCase):
    def test_pass_and_record_trace(self):
        with tempfile.TemporaryDirectory() as directory:
            worktree = Path(directory)
            (worktree / "ok.py").write_text("value = 1\n")
            result = run_verifier("t1", worktree, ["python", "-c", "print('ok')"], timeout_seconds=2)
            self.assertTrue(result.passed)
            trace = RolloutTrace("t1", "synthetic")
            trace.record("tool_call", command="python -c ...")
            trace.finish(result.to_dict())
            self.assertEqual(trace.events[-1]["kind"], "verifier_result")

    def test_timeout_is_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            worktree = Path(directory)
            result = run_verifier("t2", worktree, ["python", "-c", "import time; time.sleep(1)"], timeout_seconds=0.01)
            self.assertFalse(result.passed)
            self.assertTrue(result.timed_out)

    def test_syntax_error_is_patch_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            worktree = Path(directory)
            (worktree / "broken.py").write_text("def broken(:\n")
            result = run_verifier("t3", worktree, ["python", "-c", "print('never')"])
            self.assertFalse(result.passed)
            self.assertFalse(result.patch_valid)

