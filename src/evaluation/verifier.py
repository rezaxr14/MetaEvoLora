"""Executable task verification with bounded subprocesses."""

from __future__ import annotations

import os
import math
import signal
import stat
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence


MAX_VALIDATED_PYTHON_FILE_BYTES = 4 * 1024 * 1024
MAX_VALIDATED_PYTHON_TOTAL_BYTES = 16 * 1024 * 1024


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
        root = Path(worktree).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        return False, f"task workspace is unavailable: {exc}"
    if not root.is_dir():
        return False, "task workspace path must name a directory"
    try:
        git_repo = subprocess.run(
            ["git", "-c", "core.fsmonitor=false", "rev-parse", "--is-inside-work-tree"],
            cwd=root, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, timeout=10,
        )
        if git_repo.returncode == 0:
            diff = subprocess.run(
                ["git", "-c", "core.fsmonitor=false", "diff", "--check", "--no-ext-diff"],
                cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=10,
            )
            if diff.returncode != 0:
                return False, "git diff --check failed (whitespace error or repository validation error)"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    sources = None
    try:
        changed = subprocess.run(
            ["git", "-c", "core.fsmonitor=false", "diff", "HEAD", "--name-only", "--diff-filter=ACMR", "--", "*.py"],
            cwd=root,
            text=True,
            capture_output=True,
            timeout=10,
            check=True,
        )
        untracked = subprocess.run(
            ["git", "-c", "core.fsmonitor=false", "ls-files", "--others", "--exclude-standard", "--", "*.py"],
            cwd=root,
            text=True,
            capture_output=True,
            timeout=10,
            check=True,
        )
        names = set(changed.stdout.splitlines()) | set(untracked.stdout.splitlines())
        sources = [worktree / name for name in sorted(names)]
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        # Non-Git fixtures have no changed-file list, so retain the full-tree check.
        sources = root.rglob("*.py")
    total_bytes = 0
    for source in sources:
        try:
            resolved = source.resolve(strict=True)
            if resolved == root or root not in resolved.parents:
                return False, f"Python source resolves outside task workspace: {source}"
            info = source.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                return False, f"Python source must be a singly-linked regular file: {source}"
            if info.st_size > MAX_VALIDATED_PYTHON_FILE_BYTES:
                return False, f"Python source exceeds the {MAX_VALIDATED_PYTHON_FILE_BYTES}-byte validation limit: {source}"
            total_bytes += info.st_size
            if total_bytes > MAX_VALIDATED_PYTHON_TOTAL_BYTES:
                return False, f"Python sources exceed the {MAX_VALIDATED_PYTHON_TOTAL_BYTES}-byte total validation limit"
            descriptor = os.open(source, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            with os.fdopen(descriptor, "rb") as stream:
                opened_info = os.fstat(stream.fileno())
                if not stat.S_ISREG(opened_info.st_mode) or opened_info.st_nlink != 1:
                    return False, f"Python source changed to a non-regular or linked file while opening: {source}"
                if opened_info.st_size > MAX_VALIDATED_PYTHON_FILE_BYTES:
                    return False, f"Python source grew beyond the validation limit while opening: {source}"
                data = stream.read(MAX_VALIDATED_PYTHON_FILE_BYTES + 1)
            if len(data) > MAX_VALIDATED_PYTHON_FILE_BYTES:
                return False, f"Python source grew beyond the validation limit while being read: {source}"
            compile(data, str(source), "exec")
        except (OSError, RuntimeError, SyntaxError, ValueError) as exc:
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
