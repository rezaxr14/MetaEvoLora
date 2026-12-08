"""Executable task verification with bounded subprocesses."""

from __future__ import annotations

import os
import math
import signal
import subprocess
import threading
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


def _drain_tail(stream, state: dict, limit: int = 20000) -> None:
    tail = bytearray()
    while True:
        chunk = stream.read(8192)
        if not chunk:
            break
        tail.extend(chunk)
        if len(tail) > limit:
            del tail[:-limit]
    state["tail"] = bytes(tail)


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
    if isinstance(command, (str, bytes)) or not isinstance(command, Sequence) or not command:
        raise ValueError("command must be a non-empty sequence of arguments")
    if any(not isinstance(argument, str) for argument in command) or not command[0]:
        raise ValueError("command arguments must be strings with a non-empty executable")
    started = time.monotonic()
    patch_valid, patch_error = validate_patch(worktree)
    if not patch_valid:
        return TaskResult(task_id, False, None, False, time.monotonic() - started, "", patch_error, False)
    safe_env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"}
    process_group_args = {"start_new_session": True} if os.name == "posix" else {}
    try:
        process = subprocess.Popen(
            list(command),
            cwd=worktree,
            env=safe_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **process_group_args,
        )
    except OSError as exc:
        return TaskResult(task_id, False, None, False, time.monotonic() - started, "", str(exc)[-20000:], True)

    stdout_state: dict = {}
    stderr_state: dict = {}
    stdout_thread = threading.Thread(target=_drain_tail, args=(process.stdout, stdout_state), daemon=True)
    stderr_thread = threading.Thread(target=_drain_tail, args=(process.stderr, stderr_state), daemon=True)
    stdout_thread.start()
    stderr_thread.start()
    timed_out = False
    try:
        process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            process.kill()
        process.wait()
    stdout_thread.join()
    stderr_thread.join()
    stdout = stdout_state.get("tail", b"").decode("utf-8", errors="replace")
    stderr = stderr_state.get("tail", b"").decode("utf-8", errors="replace")
    if timed_out:
        return TaskResult(task_id, False, None, True, time.monotonic() - started, stdout, stderr, True)
    return TaskResult(task_id, process.returncode == 0, process.returncode, False, time.monotonic() - started, stdout, stderr, True)
