"""Run teacher-authored NumPy operators in a Linux Bubblewrap sandbox.

This runner fails closed when Bubblewrap or its required namespaces are
unavailable. It exposes only the read-only Python runtime, a private temporary
directory, and the operator's adapter input/output directory; it unshares the
network namespace and applies process resource limits. The kernel remains part
of the trusted computing base, so this is defense in depth rather than a claim
of protection against kernel vulnerabilities.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import zipfile
from numbers import Integral, Real
from pathlib import Path
from typing import Mapping

import numpy as np


_WORKER = r'''import ast
import json
import resource
import sys

resource.setrlimit(resource.RLIMIT_AS, (__MEMORY_BYTES__, __MEMORY_BYTES__))
resource.setrlimit(resource.RLIMIT_CPU, (__CPU_SECONDS__, __CPU_SECONDS__))
resource.setrlimit(resource.RLIMIT_FSIZE, (__FILE_BYTES__, __FILE_BYTES__))
resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
resource.setrlimit(resource.RLIMIT_NPROC, (32, 32))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

import numpy as np

def fail(message):
    with open('/work/error.json', 'w', encoding='utf-8') as stream:
        json.dump({'error': str(message)[:2000]}, stream, allow_nan=False)
    raise SystemExit(1)

try:
    with open('/work/manifest.json', encoding='utf-8') as stream:
        manifest = json.load(stream)
    names = manifest['modules']
    shapes = manifest['shapes']
    with np.load('/work/factors.npz', allow_pickle=False) as archive:
        factors = {name: (archive[f'a{i}'].copy(), archive[f'b{i}'].copy())
                   for i, name in enumerate(names)}

    source = open('/work/operator.py', encoding='utf-8').read()
    tree = ast.parse(source, filename='teacher_operator.py', mode='exec')
    forbidden = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal,
                 ast.With, ast.Try, ast.Lambda)
    if any(isinstance(node, forbidden) for node in ast.walk(tree)):
        fail('operator contains a forbidden syntax construct')
    namespace = {'np': np, '__builtins__': {
        'len': len, 'range': range, 'min': min, 'max': max,
    }}
    exec(compile(tree, 'teacher_operator.py', 'exec'), namespace, namespace)
    operator = namespace.get('operate')
    if not callable(operator):
        fail('operator source must define operate(factors)')
    result = operator(factors)
    if not isinstance(result, dict) or set(result) != set(names):
        fail('operator must return the same module keys')

    output = {}
    for i, name in enumerate(names):
        pair = result[name]
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            fail('invalid factor pair for ' + name)
        a, b = pair
        if not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray):
            fail('factors must be NumPy arrays for ' + name)
        if a.shape != tuple(shapes[name][0]) or b.shape != tuple(shapes[name][1]):
            fail('invalid factor shape for ' + name)
        if a.dtype.kind != 'f' or b.dtype.kind != 'f':
            fail('factors must use floating-point dtypes for ' + name)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            fail('non-finite factor value for ' + name)
        output['a' + str(i)] = a
        output['b' + str(i)] = b
    np.savez('/work/result.npz', **output)
except SystemExit:
    raise
except BaseException as exc:
    fail(type(exc).__name__ + ': ' + str(exc))
'''


class BubblewrapOperatorRunner:
    """Callable operator executor with filesystem/network isolation and limits.

    The runner is Linux-only and requires Bubblewrap user, PID, and network
    namespaces. It raises rather than falling back to in-process execution.
    The writable sandbox is limited to temporary operator inputs/outputs and
    private ``/tmp``; repository, home, and dataset paths are not mounted.
    """

    def __init__(
        self,
        *,
        timeout_seconds: float = 20.0,
        cpu_seconds: int = 10,
        memory_bytes: int = 2 * 1024**3,
        max_file_bytes: int = 256 * 1024**2,
        bubblewrap: str = "bwrap",
    ) -> None:
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, Real) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        for name, value in (("cpu_seconds", cpu_seconds), ("memory_bytes", memory_bytes), ("max_file_bytes", max_file_bytes)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        executable = shutil.which(bubblewrap)
        if executable is None:
            raise RuntimeError("Bubblewrap is required; refusing in-process operator execution")
        self.executable = executable
        try:
            version_result = subprocess.run(
                [self.executable, "--version"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=5,
                check=True,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError("could not identify the Bubblewrap runtime") from exc
        self.version = version_result.stdout.strip()[:200]
        if not self.version:
            raise RuntimeError("Bubblewrap returned an empty version string")
        self.timeout_seconds = float(timeout_seconds)
        self.cpu_seconds = int(cpu_seconds)
        self.memory_bytes = int(memory_bytes)
        self.max_file_bytes = int(max_file_bytes)

    def manifest(self) -> dict[str, object]:
        """Return JSON-safe executor identity and limits for experiment records."""
        return {
            "executor": "bubblewrap",
            "version": self.version,
            "executable": self.executable,
            "limits": {
                "wall_seconds": self.timeout_seconds,
                "cpu_seconds": self.cpu_seconds,
                "memory_bytes": self.memory_bytes,
                "max_file_bytes": self.max_file_bytes,
                "max_source_bytes": 1_000_000,
                "max_modules": 4096,
            },
            "namespaces": ["user", "pid", "network", "ipc", "uts"],
            "network_access": False,
        }

    def __call__(
        self,
        source: str,
        factors: Mapping[str, tuple[np.ndarray, np.ndarray]],
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        if not isinstance(source, str) or not source.strip():
            raise ValueError("operator source must be a non-empty string")
        if len(source.encode("utf-8")) > 1_000_000:
            raise ValueError("operator source exceeds the 1 MB limit")
        if not isinstance(factors, Mapping) or not factors:
            raise ValueError("factors must be a non-empty mapping")

        arrays: dict[str, np.ndarray] = {}
        modules = []
        shapes = {}
        total_bytes = 0
        if len(factors) > 4096:
            raise ValueError("adapter exceeds the 4096-module limit")
        for index, (name, pair) in enumerate(factors.items()):
            if not isinstance(name, str) or not name or len(name) > 512:
                raise ValueError("module names must be non-empty strings no longer than 512 characters")
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f"{name}: factors must be a pair")
            a, b = pair
            if any(not isinstance(array, np.ndarray) or array.dtype.kind != "f" for array in (a, b)):
                raise ValueError(f"{name}: factors must be floating-point NumPy arrays")
            if a.ndim != 2 or b.ndim != 2 or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError(f"{name}: factors must be finite matrices")
            modules.append(name)
            shapes[name] = [list(a.shape), list(b.shape)]
            arrays[f"a{index}"] = a
            arrays[f"b{index}"] = b
            total_bytes += a.nbytes + b.nbytes
        if total_bytes > self.max_file_bytes:
            raise ValueError("adapter factors exceed the configured file-size limit")

        with tempfile.TemporaryDirectory(prefix="metaevolora-operator-") as temporary:
            root = Path(temporary)
            inputs = root / "inputs"
            inputs.mkdir()
            result_path = root / "result.npz"
            error_path = root / "error.json"
            result_path.touch()
            error_path.touch()
            (inputs / "operator.py").write_text(source, encoding="utf-8")
            (inputs / "worker.py").write_text(
                _WORKER.replace("__MEMORY_BYTES__", str(self.memory_bytes))
                .replace("__CPU_SECONDS__", str(self.cpu_seconds))
                .replace("__FILE_BYTES__", str(self.max_file_bytes)),
                encoding="utf-8",
            )
            (inputs / "manifest.json").write_text(
                json.dumps({"modules": modules, "shapes": shapes}, allow_nan=False),
                encoding="utf-8",
            )
            (inputs / "result.npz").touch()
            (inputs / "error.json").touch()
            np.savez(inputs / "factors.npz", **arrays)
            if (inputs / "factors.npz").stat().st_size > self.max_file_bytes:
                raise ValueError("serialized adapter factors exceed the configured file-size limit")

            command = self._command(inputs, result_path, error_path)
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                start_new_session=True,
            )
            try:
                return_code = process.wait(timeout=self.timeout_seconds)
            except subprocess.TimeoutExpired as exc:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                raise TimeoutError("teacher operator exceeded its wall-clock limit") from exc

            if return_code != 0:
                if error_path.is_file() and error_path.stat().st_size <= 4096:
                    try:
                        payload = json.loads(error_path.read_text(encoding="utf-8"))
                        message = payload.get("error") if isinstance(payload, dict) else None
                    except (json.JSONDecodeError, OSError):
                        message = None
                    if isinstance(message, str) and message:
                        raise RuntimeError(f"sandboxed operator failed: {message[:2000]}")
                raise RuntimeError(f"sandboxed operator failed with exit code {return_code}")

            if not result_path.is_file() or result_path.stat().st_size > self.max_file_bytes:
                raise ValueError("sandboxed operator produced a missing or oversized result")
            expected_keys = {f"a{i}.npy" for i in range(len(modules))} | {f"b{i}.npy" for i in range(len(modules))}
            self._validate_archive(result_path, expected_keys, shapes, modules)
            result = {}
            with np.load(result_path, allow_pickle=False) as archive:
                for index, name in enumerate(modules):
                    a = archive[f"a{index}"].copy()
                    b = archive[f"b{index}"].copy()
                    if a.dtype.kind != "f" or b.dtype.kind != "f" or not np.isfinite(a).all() or not np.isfinite(b).all():
                        raise ValueError(f"sandboxed operator returned invalid factors for {name}")
                    result[name] = (a, b)
            return result

    def _command(self, inputs: Path, result_path: Path, error_path: Path) -> list[str]:
        args = [
            self.executable,
            "--die-with-parent",
            "--new-session",
            "--unshare-user",
            "--unshare-pid",
            "--unshare-net",
            "--unshare-ipc",
            "--unshare-uts",
        ]
        mounted = []
        for source in (Path("/usr"), Path("/lib"), Path("/lib64")):
            resolved = source.resolve()
            if source.exists():
                destination = str(source)
                args.extend(["--dir", destination, "--ro-bind", str(resolved), destination])
                mounted.append(source)
        created_directories = {"/usr", "/lib", "/lib64"}
        prefixes = sorted({sys.prefix, sys.base_prefix}, key=lambda value: len(Path(value).resolve().parts))
        for prefix_value in prefixes:
            prefix = Path(prefix_value).resolve()
            if any(prefix == root or root in prefix.parents for root in mounted):
                continue
            current = Path("/")
            for part in prefix.parts[1:]:
                current = current / part
                if str(current) not in created_directories:
                    args.extend(["--dir", str(current)])
                    created_directories.add(str(current))
            args.extend(["--ro-bind", str(prefix), str(prefix)])
            mounted.append(prefix)

        args.extend(["--dir", "/etc"])
        loader_cache = Path("/etc/ld.so.cache")
        if loader_cache.is_file():
            args.extend(["--ro-bind", str(loader_cache), str(loader_cache)])
        args.extend([
            "--dev", "/dev",
            "--proc", "/proc",
            "--size", str(min(self.max_file_bytes, 64 * 1024**2)),
            "--tmpfs", "/tmp",
            "--dir", "/work",
            "--ro-bind", str(inputs), "/work",
            "--bind", str(result_path), "/work/result.npz",
            "--bind", str(error_path), "/work/error.json",
            "--chdir", "/work",
            "--clearenv",
            "--setenv", "HOME", "/tmp",
            "--setenv", "PATH", "/usr/bin:/bin",
            "--setenv", "LC_ALL", "C",
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--setenv", "OPENBLAS_NUM_THREADS", "1",
            "--setenv", "OMP_NUM_THREADS", "1",
            "--setenv", "MKL_NUM_THREADS", "1",
            "--disable-userns",
            "--cap-drop", "ALL",
            "--",
            sys.executable,
            "-I",
            "/work/worker.py",
        ])
        return args

    def _validate_archive(
        self,
        path: Path,
        expected_keys: set[str],
        shapes: dict[str, list[list[int]]],
        modules: list[str],
    ) -> None:
        try:
            with zipfile.ZipFile(path) as archive:
                infos = archive.infolist()
                if len(infos) != len(expected_keys) or {info.filename for info in infos} != expected_keys:
                    raise ValueError("sandboxed operator returned unexpected array keys")
                total_size = 0
                for info in infos:
                    if info.compress_type != zipfile.ZIP_STORED:
                        raise ValueError("sandboxed operator output must be uncompressed")
                    total_size += info.file_size
                    if total_size > self.max_file_bytes:
                        raise ValueError("sandboxed operator output exceeds the file-size limit")
                    with archive.open(info) as stream:
                        version = np.lib.format.read_magic(stream)
                        if version == (1, 0):
                            shape, _fortran, dtype = np.lib.format.read_array_header_1_0(
                                stream, max_header_size=65536
                            )
                        elif version == (2, 0):
                            shape, _fortran, dtype = np.lib.format.read_array_header_2_0(
                                stream, max_header_size=65536
                            )
                        else:
                            raise ValueError(f"unsupported NPZ array version {version!r}")
                        payload_offset = stream.tell()
                    index = int(info.filename[1:-4])
                    name = modules[index]
                    is_a = info.filename.startswith("a")
                    expected_shape = tuple(shapes[name][0 if is_a else 1])
                    if tuple(shape) != expected_shape or dtype.kind != "f":
                        raise ValueError(f"sandboxed operator returned invalid array metadata for {name}")
                    if math.prod(shape) * dtype.itemsize != info.file_size - payload_offset:
                        raise ValueError(f"sandboxed operator returned truncated array data for {name}")
        except (zipfile.BadZipFile, OSError, EOFError) as exc:
            raise ValueError("sandboxed operator returned an invalid NPZ archive") from exc
