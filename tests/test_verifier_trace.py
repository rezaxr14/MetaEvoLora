import tempfile
import subprocess
import unittest
import math
from pathlib import Path

from src.agent.trace import RolloutTrace
from src.evaluation.verifier import run_verifier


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

    def test_invalid_timeout_limits_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            worktree = Path(directory)
            for timeout in (0, -1, math.nan, math.inf):
                with self.subTest(timeout=timeout):
                    with self.assertRaises(ValueError):
                        run_verifier("invalid-timeout", worktree, ["python", "-c", "pass"], timeout_seconds=timeout)

    def test_syntax_error_is_patch_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            worktree = Path(directory)
            (worktree / "broken.py").write_text("def broken(:\n")
            result = run_verifier("t3", worktree, ["python", "-c", "print('never')"])
            self.assertFalse(result.passed)
            self.assertFalse(result.patch_valid)

    def test_git_worktree_only_compiles_changed_python_files(self):
        with tempfile.TemporaryDirectory() as directory:
            worktree = Path(directory)
            subprocess.run(["git", "init", "-q"], cwd=worktree, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=worktree, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=worktree, check=True)
            (worktree / "unchanged.py").write_text("def invalid(:\n")
            subprocess.run(["git", "add", "unchanged.py"], cwd=worktree, check=True)
            subprocess.run(["git", "commit", "-qm", "baseline"], cwd=worktree, check=True)
            (worktree / "changed.py").write_text("value = 1\n")
            result = run_verifier("t4", worktree, ["python", "-c", "print('ok')"], timeout_seconds=2)
            self.assertTrue(result.passed)

            (worktree / "changed.py").write_text("def broken(:\n")
            result = run_verifier("t5", worktree, ["python", "-c", "print('never')"], timeout_seconds=2)
            self.assertFalse(result.passed)
            self.assertFalse(result.patch_valid)

