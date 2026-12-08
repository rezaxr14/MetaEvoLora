# Kaggle run preparation

The first cell in a Kaggle session should capture the runtime before changing
packages or downloading model files:

```python
import sys
sys.path.insert(0, "/kaggle/input/metaevolora")  # set this to the attached repository root
from src.kaggle_preflight import collect
import json
from pathlib import Path

manifest = collect()
out = Path("/kaggle/working/experiments/results/kaggle_preflight.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest, indent=2))
```

Alternatively, with the project root on `PYTHONPATH`:

```bash
python -m src.kaggle_preflight --output /kaggle/working/kaggle_preflight.json
```

The report records package versions, CUDA and GPU details, and available disk
space. It records only the presence of a few Kaggle runtime markers; it never
reads or prints environment variable values, API tokens, or Kaggle secrets.
It also records whether Bubblewrap is installed and whether a bounded
user/PID/network-namespace probe succeeds. Do not start repository-task agent
or verifier commands unless `bubblewrap.namespace_probe_passed` is true.

## Pinned Qwen3.5 architecture inventory

After capturing the runtime and identifying the immutable Hugging Face model
revision, inspect the config and module shapes without loading checkpoint
weights. `QWEN35_MODEL_REVISION` must be the full 40-character commit SHA shown
for the model repository; mutable names such as `main` are rejected.

```bash
export QWEN35_MODEL_REVISION="$(python -c 'from huggingface_hub import model_info; print(model_info("Qwen/Qwen3.5-2B").sha)')"
printf 'Pinned Qwen3.5-2B revision: %s\n' "$QWEN35_MODEL_REVISION"
PYTHONPATH=/kaggle/input/metaevolora python -m src.models.inspect_qwen \
  Qwen/Qwen3.5-2B \
  --revision "$QWEN35_MODEL_REVISION" \
  --output /kaggle/working/experiments/results/qwen_architecture_manifest.json
PYTHONPATH=/kaggle/input/metaevolora python -m src.models.summarize_qwen_inventory \
  /kaggle/working/experiments/results/qwen_architecture_manifest.json \
  --output /kaggle/working/research/qwen_architecture_parameter_cost.csv
```

The inspector uses the installed Transformers Qwen3.5 model class, puts model
construction on meta tensors, and sets `trust_remote_code=False`. The manifest
records the model ID, pinned revision, and library/runtime versions. Keep the
manifest and its hash beside the run artifacts; it does not include model
weights.

Use `src/evaluation/bubblewrap_task_runner.py` for repository-task processes.
`run_agent` exposes only the writable task workspace; `run_verifier` mounts the
separate scoring harness read-only at `/harness`. Record `runner.manifest()`
with run metadata. The older `run_verifier` function is a bounded host
subprocess wrapper and is suitable only for trusted commands, not untrusted
agent or benchmark task code. Namespace support and the full reward-hacking
audit must be confirmed on the target Kaggle image before evaluation.
The read-only mount prevents candidate code from modifying harness files, but
does not prevent code executed by the verifier from reading those files. Do
not treat it as protection for secret tests. Use only public or disclosure-safe
verifier inputs until the harness can isolate scoring logic from candidate
code, and record this limitation in the evaluation plan.

For a single command-level attempt, `src.evaluation.evaluate_task` connects
the runner to an atomic `RolloutTrace` and `ExperimentBudget`. It counts an
`environment_rollouts` unit when an agent command is attempted and an
`evaluation_episodes` unit only when verifier execution starts. It does not
estimate tokens, GPU time, training updates, or teacher usage; those counters
must be populated by the eventual model/tool integration from measured data.
After a controller restart, `src.evaluation.load_budget_from_trace(path)` can
recover the latest cumulative budget snapshot from that task's trace. It
rejects missing, malformed, or decreasing snapshots rather than resetting
counters silently.

For serial multi-task runs, use `RunBudgetLedger` to persist measured
run-level costs and reconcile each task trace before starting the next task:
use one controller process per ledger.

```python
from pathlib import Path
from src.orchestration.run_ledger import RunBudgetLedger

ledger_path = Path("/kaggle/working/run/ledger.json")
ledger = RunBudgetLedger.create(
    ledger_path,
    run_id="pilot-seed0",
    limits={"environment_rollouts": 20, "evaluation_episodes": 20},
)
task_budget = ledger.begin_task(
    "task-001",
    Path("/kaggle/working/run/task-001.json"),
    protected_roots=(worktree, verifier_harness),
)
try:
    # Call evaluate_task with the configured task arguments, plus:
    # budget=task_budget, budget_limits=ledger.limits
    ...
finally:
    ledger.reconcile_pending()
```

After restart, load the same ledger and reconcile any pending task before
starting more work:

```python
ledger = RunBudgetLedger.load(ledger_path)
ledger.reconcile_pending()
ledger.verify_trace_receipts()
```

Before analysis, `verify_trace_receipts()` checks the recorded trace hashes. If
the task trace exists, its checked counter delta is committed
once; if no trace exists, the pending task is cleared because `evaluate_task`
writes its initial charged checkpoint before launching a command. The ledger
requires the ledger and traces to stay outside the writable task workspace
and verifier harness. It allows only one pending task, so this interface
deliberately serializes task attempts. Use `charge_external(reason=..., ...)` for measured training or
teacher costs between tasks; never estimate counters this command path cannot
observe. Preserve the ledger and every referenced trace together. The ledger
supports one controlling process and makes no concurrency guarantee for
multiple controllers writing the same run.

## Dataset split materialization

After licensing/provenance review and row-level schema inspection, convert the
approved pilot rows and held-out benchmark rows to JSONL. Preserve the source
revision and file hashes. Then run the repository-disjoint splitter to a new
output directory:

```bash
PYTHONPATH=/kaggle/input/metaevolora python -m src.data_splits \
  /kaggle/working/materialized/openhands_pilot.jsonl \
  /kaggle/working/data/manifests/openhands_pilot_seed0 \
  --seed 0 \
  --against /kaggle/working/materialized/heldout_benchmarks.jsonl
```

The held-out comparison fails closed if any candidate row shares a normalized
repository, task, commit, or patch with the held-out file. This policy also
blocks a repository appearing on both sides. The output directory must not
already exist. Preserve its split JSONL files, row-assignment index, and
`manifest.json`; the manifest records input/output hashes, repository
assignments, actual split proportions, deviations from requested proportions,
and the quarantined fraction. Review quarantined rows and keep all split
artifacts under `/kaggle/working` for download.

Keep experiment outputs under `/kaggle/working` so they can be downloaded or
saved from the notebook after a session. Treat `/kaggle/temp` and other scratch
locations as ephemeral. Do not install a new Torch build until the preflight
report captures the provided image's existing Torch and CUDA versions. Then
choose package versions that match that runtime and record the final set in the
run manifest.

The API token is not needed for the runtime preflight. If later workflow steps
need Kaggle authentication, provide it to the notebook through Kaggle's secret
store and read it at runtime; never put the token in this repository, a notebook
output, or an experiment manifest.
