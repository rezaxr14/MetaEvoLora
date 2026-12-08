"""Write hashes and runtime metadata for the tracked CPU research artifacts."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path("experiments/results/cpu_reproduction_manifest.json")
ARTIFACTS = (
    "src/orchestration/operator_benchmark.py",
    "src/orchestration/basis_invariance.py",
    "src/orchestration/basis_condition_sweep.py",
    "src/orchestration/cpu_reproduction_manifest.py",
    "src/orchestration/run_ledger.py",
    "src/evaluation/bubblewrap_task_runner.py",
    "src/evaluation/verifier.py",
    "src/evaluation/session.py",
    "src/evaluation/__init__.py",
    "src/genetic/torch_adapter.py",
    "src/models/inspect_qwen.py",
    "src/models/summarize_qwen_inventory.py",
    "src/teacher/controller.py",
    "src/teacher/bubblewrap_runner.py",
    "src/data_audit.py",
    "src/data_splits.py",
    "paper/generate_tables.py",
    "paper/generate_figures.py",
    "paper/generate_todo_register.py",
    "paper/main.tex",
    "paper/sections/results.tex",
    "paper/sections/experimental_design.tex",
    "paper/sections/appendix_protocol.tex",
    "paper/sections/limitations.tex",
    "paper/sections/figure_gallery.tex",
    "experiments/results/operator_benchmark.csv",
    "experiments/results/basis_invariance.csv",
    "experiments/results/basis_condition_sweep.csv",
    "paper/tables/cpu_operator_results.csv",
    "paper/tables/basis_condition_results.csv",
    "paper/tables/cpu_operator_table.tex",
    "paper/tables/basis_condition_table.tex",
    "paper/figures/operator_improvement.png",
    "paper/figures/mutation_improvement.png",
    "paper/figures/basis_sensitivity.png",
    "paper/figures/basis_condition_sweep.png",
    "paper/figures/teacher_evolution_workflow.png",
    "paper/figures/experiment_matrix.png",
    "paper/figures/qwen_default_lora_costs.png",
    "paper/references.bib",
    "research/novelty_audit.md",
    "research/related_work_matrix.csv",
    "research/qwen_checkpoint_audit.md",
    "paper/main.pdf",
    "paper/todo_register.csv",
    "kaggle/README.md",
    "data/dataset_audit.csv",
    "experiments/results/qwen_architecture_manifest_default.json",
    "research/qwen_architecture_parameter_cost_default.csv",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_value(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return result.stdout.strip()


def build() -> dict:
    missing = [name for name in ARTIFACTS if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError("missing CPU research artifacts: " + ", ".join(missing))
    status = _git_value("status", "--porcelain")
    packages = {}
    for package in ("numpy", "matplotlib"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    return {
        "schema_version": 1,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_commit": _git_value("rev-parse", "HEAD"),
        "working_tree_clean_before_manifest": not status,
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": packages,
        },
        "commands": [
            "PYTHONPATH=. python -m src.orchestration.operator_benchmark --seeds 100 --output experiments/results/operator_benchmark.csv",
            "PYTHONPATH=. python -m src.orchestration.basis_invariance --seeds 1000 --output experiments/results/basis_invariance.csv",
            "PYTHONPATH=. python -m src.orchestration.basis_condition_sweep --seeds 100 --output experiments/results/basis_condition_sweep.csv",
            "python paper/generate_tables.py",
            "python paper/generate_figures.py",
            "cd paper && pdflatex -interaction=nonstopmode -halt-on-error main.tex (run BibTeX and LaTeX again to resolve references)",
            "PYTHONPATH=. python -m src.models.inspect_qwen --local-default --output experiments/results/qwen_architecture_manifest_default.json (optional CPU Torch/Transformers/Accelerate stack)",
            "python -c 'from huggingface_hub import model_info; print(model_info(\"Qwen/Qwen3.5-2B\").sha)' (resolve then record the immutable public model revision)",
            "PYTHONPATH=. python -m src.models.inspect_qwen Qwen/Qwen3.5-2B --revision \"${QWEN35_MODEL_REVISION}\" --output experiments/results/qwen_architecture_manifest.json (full pinned checkpoint commit required; remote code disabled)",
            "python -m src.models.summarize_qwen_inventory",
            "python -B -m src.orchestration.cpu_reproduction_manifest",
        ],
        "experiment_scope": {
            "operator_benchmark": {"seeds": 100, "scope": "synthetic tensor target distance"},
            "basis_invariance": {"seeds": 1000, "scope": "equivalent orthogonal factor bases"},
            "basis_condition_sweep": {
                "seeds_per_cell": 100,
                "condition_numbers": [1, 2, 5, 10, 20, 50, 100],
                "operators": ["factor_interpolation", "effective_interpolation", "svd_subspace"],
                "scope": "synthetic finite-precision tensor diagnostic",
            },
        },
        "limitations": [
            "These artifacts do not report model training or coding-agent performance.",
            "Bibliographic entries still marked for audit remain unverified.",
        ],
        "files": {
            name: {
                "sha256": _sha256(ROOT / name),
                "size_bytes": (ROOT / name).stat().st_size,
            }
            for name in ARTIFACTS
        },
    }


def write_manifest(output: Path = OUTPUT) -> dict:
    output = Path(output)
    target = output if output.is_absolute() else ROOT / output
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = build()
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, target)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    payload = write_manifest(args.output)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
