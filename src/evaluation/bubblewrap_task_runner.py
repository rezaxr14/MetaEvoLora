"""Run repository-task commands in a fail-closed Bubblewrap sandbox.

Agent commands receive only a writable task workspace. Verifier commands may
also receive a separate read-only harness directory so tests and scoring code
can remain outside the agent's writable tree. The sandbox removes the network
namespace, clears inherited environment variables, exposes the system runtime
read-only, bounds common process resources, and streams only bounded output
tails. This is defense in depth, not a replacement for an audited benchmark
harness or a security boundary against kernel vulnerabilities.
"""

from __future__ import annotations

import math
import os
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from numbers import Integral, Real
from pathlib import Path
from typing import Sequence

try:
    import resource
except ImportError:  # Linux-only runner; preserve importability on other platforms.
    resource = None

from .verifier import TaskResult, validate_patch


def _drain_tail(stream, state: dict, limit: int) -> None:
    tail = bytearray()
    while True:
        chunk = stream.read(8192)
        if not chunk:
            break
        tail.extend(chunk)
        if len(tail) > limit:
            del tail[:-limit]
    state["tail"] = bytes(tail)


def _set_limits(cpu_seconds: int, memory_bytes: int, max_file_bytes: int, max_processes: int) -> None:
    if resource is None:
        raise RuntimeError("POSIX resource limits are unavailable")
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
    resource.setrlimit(resource.RLIMIT_FSIZE, (max_file_bytes, max_file_bytes))
    resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
    resource.setrlimit(resource.RLIMIT_NPROC, (max_processes, max_processes))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


class BubblewrapTaskRunner:
    """Execute agent/verifier commands with separate task and harness mounts.

    ``run_agent`` does not mount a verifier harness. ``run_verifier`` mounts
    the supplied harness read-only at ``/harness`` and the task workspace
    read-write at ``/task``. Use distinct directories for these arguments.
    Read-only mounting prevents changes to harness files; it does not hide
    them from candidate code that runs in the verifier process. The verifier
    is therefore unsuitable for secret tests unless the harness is designed
    to tolerate that disclosure or a stronger execution split is provided.
    This class never falls back to host execution when Bubblewrap is absent or
    its required namespaces cannot be created.
    """

    def __init__(
        self,
        *,
        timeout_seconds: float = 60.0,
        cpu_seconds: int = 55,
        memory_bytes: int = 4 * 1024**3,
        max_file_bytes: int = 512 * 1024**2,
        max_processes: int = 64,
        max_output_bytes: int = 20_000,
        bubblewrap: str = "bwrap",
    ) -> None:
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, Real) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        for name, value in (
            ("cpu_seconds", cpu_seconds),
            ("memory_bytes", memory_bytes),
            ("max_file_bytes", max_file_bytes),
            ("max_processes", max_processes),
            ("max_output_bytes", max_output_bytes),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if os.name != "posix" or not sys.platform.startswith("linux"):
            raise RuntimeError("Bubblewrap task execution is available only on Linux")
        executable = shutil.which(bubblewrap)
        if executable is None:
            raise RuntimeError("Bubblewrap is required; refusing host task execution")
        try:
            result = subprocess.run(
                [executable, "--version"], stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, timeout=5, check=True,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError("could not identify the Bubblewrap runtime") from exc
        if not result.stdout.strip():
            raise RuntimeError("Bubblewrap returned an empty version string")

        self.executable = executable
        self.version = result.stdout.strip()[:200]
        self.timeout_seconds = float(timeout_seconds)
        self.cpu_seconds = int(cpu_seconds)
        self.memory_bytes = int(memory_bytes)
        self.max_file_bytes = int(max_file_bytes)
        self.max_processes = int(max_processes)
        self.max_output_bytes = int(max_output_bytes)

    def manifest(self) -> dict[str, object]:
        return {
            "executor": "bubblewrap_task_runner",
            "version": self.version,
            "executable": self.executable,
            "limits": {
                "wall_seconds": self.timeout_seconds,
                "cpu_seconds": self.cpu_seconds,
                "memory_bytes": self.memory_bytes,
                "max_file_bytes": self.max_file_bytes,
                "max_processes": self.max_processes,
                "max_output_bytes_per_stream": self.max_output_bytes,
            },
            "namespaces": ["user", "pid", "network", "ipc", "uts"],
            "network_access": False,
            "agent_mounts": {"/task": "read_write"},
            "verifier_mounts": {"/task": "read_write", "/harness": "read_only"},
        }

    def run_agent(
        self,
        task_id: str,
        worktree: Path,
        command: Sequence[str],
        *,
        timeout_seconds: float | None = None,
    ) -> TaskResult:
        """Run a task-agent command with no verifier or host files mounted."""
        started = time.monotonic()
        workspace, error = self._workspace(worktree)
        if error:
            return TaskResult(task_id, False, None, False, time.monotonic() - started, "", error, False)
        if not self._has_no_external_hardlinks(workspace):
            return TaskResult(task_id, False, None, False, time.monotonic() - started, "", "task workspace contains files with multiple hard links", False)

        execution = self._execute(command, workspace, None, timeout_seconds)
        patch_valid, patch_error = validate_patch(workspace)
        stderr = execution["stderr"]
        if not patch_valid:
            stderr = (stderr + "\n" + patch_error)[-self.max_output_bytes:]
        return TaskResult(
            task_id,
            execution["return_code"] == 0 and patch_valid and not execution["timed_out"],
            execution["return_code"], execution["timed_out"],
            time.monotonic() - started, execution["stdout"], stderr, patch_valid,
        )

    def run_verifier(
        self,
        task_id: str,
        worktree: Path,
        harness_dir: Path,
        command: Sequence[str],
        *,
        timeout_seconds: float | None = None,
    ) -> TaskResult:
        """Run a verifier with task files writable and scoring harness read-only."""
        started = time.monotonic()
        workspace, error = self._workspace(worktree)
        if error:
            return TaskResult(task_id, False, None, False, time.monotonic() - started, "", error, False)
        harness, error = self._workspace(harness_dir)
        if error:
            return TaskResult(task_id, False, None, False, time.monotonic() - started, "", f"invalid verifier harness: {error}", False)
        if workspace == harness or workspace in harness.parents or harness in workspace.parents:
            return TaskResult(task_id, False, None, False, time.monotonic() - started, "", "task workspace and verifier harness must be separate, non-overlapping directories", False)
        if not self._has_no_external_hardlinks(workspace):
            return TaskResult(task_id, False, None, False, time.monotonic() - started, "", "task workspace contains files with multiple hard links", False)
        patch_valid, patch_error = validate_patch(workspace)
        if not patch_valid:
            return TaskResult(task_id, False, None, False, time.monotonic() - started, "", patch_error, False)

        execution = self._execute(command, workspace, harness, timeout_seconds)
        return TaskResult(
            task_id,
            execution["return_code"] == 0 and not execution["timed_out"],
            execution["return_code"], execution["timed_out"],
            time.monotonic() - started, execution["stdout"], execution["stderr"], patch_valid,
        )

    @staticmethod
    def _workspace(path: Path) -> tuple[Path | None, str | None]:
        try:
            resolved = Path(path).resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            return None, f"directory is unavailable: {exc}"
        if not resolved.is_dir():
            return None, "path must name an existing directory"
        return resolved, None

    @staticmethod
    def _has_no_external_hardlinks(root: Path) -> bool:
        def fail_on_walk_error(error: OSError) -> None:
            raise error

        try:
            for current, directories, filenames in os.walk(
                root, followlinks=False, onerror=fail_on_walk_error
            ):
                directories[:] = [name for name in directories if not (Path(current) / name).is_symlink()]
                for name in [*directories, *filenames]:
                    path = Path(current) / name
                    if path.is_mount():
                        return False
                    info = path.stat(follow_symlinks=False)
                    if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
                        return False
        except OSError:
            return False
        return True

    def _execute(
        self,
        command: Sequence[str],
        workspace: Path,
        harness: Path | None,
        timeout_seconds: float | None,
    ) -> dict[str, object]:
        if isinstance(command, (str, bytes)) or not isinstance(command, Sequence) or not command:
            raise ValueError("command must be a non-empty sequence of arguments")
        if any(not isinstance(argument, str) for argument in command) or not command[0]:
            raise ValueError("command arguments must be strings with a non-empty executable")
        timeout = self.timeout_seconds if timeout_seconds is None else timeout_seconds
        if isinstance(timeout, bool) or not isinstance(timeout, Real) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout_seconds must be finite and positive")

        process = subprocess.Popen(
            self._command(workspace, harness, command),
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            close_fds=True, start_new_session=True,
            preexec_fn=lambda: _set_limits(self.cpu_seconds, self.memory_bytes, self.max_file_bytes, self.max_processes),
        )
        stdout_state: dict = {}
        stderr_state: dict = {}
        stdout_thread = threading.Thread(target=_drain_tail, args=(process.stdout, stdout_state, self.max_output_bytes), daemon=True)
        stderr_thread = threading.Thread(target=_drain_tail, args=(process.stderr, stderr_state, self.max_output_bytes), daemon=True)
        stdout_thread.start()
        stderr_thread.start()
        timed_out = False
        try:
            process.wait(timeout=float(timeout))
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        stdout_thread.join()
        stderr_thread.join()
        return {
            "return_code": None if timed_out else process.returncode,
            "timed_out": timed_out,
            "stdout": stdout_state.get("tail", b"").decode("utf-8", errors="replace"),
            "stderr": stderr_state.get("tail", b"").decode("utf-8", errors="replace"),
        }

    def _command(self, workspace: Path, harness: Path | None, command: Sequence[str]) -> list[str]:
        args = [
            self.executable, "--die-with-parent", "--new-session",
            "--unshare-user", "--unshare-pid", "--unshare-net",
            "--unshare-ipc", "--unshare-uts",
        ]
        mounted: list[Path] = []
        for source in (Path("/usr"), Path("/lib"), Path("/lib64")):
            if source.exists():
                resolved = source.resolve()
                args.extend(["--dir", str(source), "--ro-bind", str(resolved), str(source)])
                mounted.append(source)

        created = {"/usr", "/lib", "/lib64"}
        for prefix_value in (sys.prefix, sys.base_prefix):
            prefix = Path(prefix_value).resolve()
            if any(prefix == root or root in prefix.parents for root in mounted):
                continue
            current = Path("/")
            for part in prefix.parts[1:]:
                current = current / part
                if str(current) not in created:
                    args.extend(["--dir", str(current)])
                    created.add(str(current))
            args.extend(["--ro-bind", str(prefix), str(prefix)])
            mounted.append(prefix)

        args.extend([
            "--dir", "/etc",
            "--dir", "/tmp",
            "--size", str(min(self.max_file_bytes, 64 * 1024**2)),
            "--tmpfs", "/tmp",
            "--dev", "/dev",
            "--proc", "/proc",
            "--dir", "/task",
            "--bind", str(workspace), "/task",
        ])
        loader_cache = Path("/etc/ld.so.cache")
        if loader_cache.is_file():
            args.extend(["--ro-bind", str(loader_cache), str(loader_cache)])
        if harness is not None:
            args.extend(["--dir", "/harness", "--ro-bind", str(harness), "/harness"])
        args.extend([
            "--symlink", "usr/bin", "/bin",
            "--chdir", "/task",
            "--clearenv",
            "--setenv", "HOME", "/tmp",
            "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin",
            "--setenv", "LC_ALL", "C",
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--setenv", "PYTHONHASHSEED", "0",
            "--setenv", "OPENBLAS_NUM_THREADS", "1",
            "--setenv", "OMP_NUM_THREADS", "1",
            "--setenv", "MKL_NUM_THREADS", "1",
            "--disable-userns", "--cap-drop", "ALL",
            "--", *command,
        ])
        return args
