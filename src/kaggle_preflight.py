"""Capture a credential-safe Kaggle runtime manifest before experiments."""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


PACKAGES = (
    "torch",
    "transformers",
    "peft",
    "accelerate",
    "datasets",
    "huggingface-hub",
    "kaggle",
    "numpy",
    "scipy",
    "pandas",
)
PATHS = ("/kaggle/input", "/kaggle/working", "/kaggle/temp", "/tmp")


def _package_versions() -> dict[str, str | None]:
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _torch_info() -> dict:
    try:
        import torch
    except ImportError:
        return {"installed": False}

    cuda_available = torch.cuda.is_available()
    devices = []
    if cuda_available:
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            devices.append(
                {
                    "index": index,
                    "name": props.name,
                    "total_memory_bytes": props.total_memory,
                    "compute_capability": f"{props.major}.{props.minor}",
                }
            )
    return {
        "installed": True,
        "version": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": cuda_available,
        "device_count": len(devices),
        "devices": devices,
        "bf16_supported": bool(cuda_available and torch.cuda.is_bf16_supported()),
    }


def _disk_info(path: str) -> dict | None:
    target = Path(path)
    if not target.exists():
        return None
    usage = shutil.disk_usage(target)
    return {
        "path": str(target),
        "total_bytes": usage.total,
        "used_bytes": usage.used,
        "free_bytes": usage.free,
    }


def _nvidia_smi() -> dict:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {"available": False}
    try:
        result = subprocess.run(
            [executable, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return {
            "available": result.returncode == 0,
            "return_code": result.returncode,
            "summary": result.stdout.strip() if result.returncode == 0 else "",
            "error": result.stderr.strip()[:1000] if result.returncode else "",
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "error": str(exc)}


def collect() -> dict:
    """Collect hardware/software metadata without reading secret values."""
    return {
        "captured_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "kaggle_context": {
            # Record only whether these non-secret runtime markers are present.
            name: bool(os.environ.get(name))
            for name in ("KAGGLE_KERNEL_RUN_TYPE", "KAGGLE_KERNEL_INTEGRATION", "KAGGLE_URL_BASE")
        },
        "packages": _package_versions(),
        "torch": _torch_info(),
        "nvidia_smi": _nvidia_smi(),
        "disks": [info for path in PATHS if (info := _disk_info(path)) is not None],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/results/kaggle_preflight.json"),
        help="path for the JSON runtime manifest",
    )
    args = parser.parse_args()
    manifest = collect()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"\nSaved runtime manifest to {args.output}")


if __name__ == "__main__":
    main()
