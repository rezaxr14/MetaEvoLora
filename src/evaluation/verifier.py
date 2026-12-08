"""Executable task verification with bounded subprocesses."""

from __future__ import annotations

import os
import math
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence


@dataclass
class TaskResult:
    task_id: str
    passed: bool
    return_code: int | None
    timed_out: bool
    duration_seconds: float
    stdout: str
    stderr: str
    patch_valid: bool

    def to_dict(self) -> dict:
        return asdict(self)


def validate_patch(worktree: Path) -> tuple[bool, str]:
    """Check whitespace errors and Python syntax without judging correctness."""
    try:
        diff = subprocess.run(["git", "diff", "--check"], cwd=worktree, text=True, capture_output=True, timeout=10)
        if diff.returncode != 0 and "not a git repository" not in (diff.stderr or "").lower():
            return False, diff.stderr or diff.stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    sources = None
    try:
        changed = subprocess.run(
            ["git", "diff", "HEAD", "--name-only", "--diff-filter=ACMR", "--", "*.py"],
            cwd=worktree,
            text=True,
            capture_output=True,
            timeout=10,
            check=True,
        )
        untracked = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard", "--", "*.py"],
            cwd=worktree,
            text=True,
            capture_output=True,
            timeout=10,
            check=True,
        )
        names = set(changed.stdout.splitlines()) | set(untracked.stdout.splitlines())
        sources = [worktree / name for name in sorted(names)]
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        # Non-Git fixtures have no changed-file list, so retain the full-tree check.
        sources = worktree.rglob("*.py")
    for source in sources:
        try:
            compile(source.read_text(), str(source), "exec")
        except (OSError, SyntaxError) as exc:
            return False, str(exc)
    return True, ""


def run_verifier(task_id: str, worktree: Path, command: Sequence[str], *, timeout_seconds: float = 60.0) -> TaskResult:
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be finite and greater than zero")
    started = time.monotonic()
    patch_valid, patch_error = validate_patch(worktree)
    if not patch_valid:
        return TaskResult(task_id, False, None, False, time.monotonic() - started, "", patch_error, False)
    safe_env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"}
    try:
        completed = subprocess.run(list(command), cwd=worktree, env=safe_env, text=True, capture_output=True, timeout=timeout_seconds)
        return TaskResult(task_id, completed.returncode == 0, completed.returncode, False, time.monotonic() - started, completed.stdout[-20000:], completed.stderr[-20000:], True)
    except subprocess.TimeoutExpired as exc:
        return TaskResult(task_id, False, None, True, time.monotonic() - started, str(exc.stdout or "")[-20000:], str(exc.stderr or "")[-20000:], True)
