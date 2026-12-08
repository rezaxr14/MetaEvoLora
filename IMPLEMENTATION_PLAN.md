# MetaEvoLoRA implementation plan

This plan is the handoff for the next Codex session. The current repository contains a CPU research core and synthetic diagnostics. The next work must move from tensor-space validation to real Qwen3.5-2B adapter training and executable coding-agent evaluation.

## 1. Reproduce the current state

From the repository root:

```bash
PYTHONPATH=. python -m unittest discover -s tests -v
PYTHONPATH=. python -m src.orchestration.operator_benchmark --seeds 100 --output experiments/results/operator_benchmark.csv
python -m src.statistics.operator_report experiments/results/operator_benchmark.csv reports_operator_benchmark.md
PYTHONPATH=. python -m src.orchestration.basis_invariance --seeds 1000 --output experiments/results/basis_invariance.csv
PYTHONPATH=. python -m src.orchestration.basis_condition_sweep --seeds 100 --output experiments/results/basis_condition_sweep.csv
python paper/generate_tables.py
python paper/generate_figures.py
python paper/generate_todo_register.py
cd paper && tectonic -X compile main.tex
cd .. && python -B -m src.orchestration.cpu_reproduction_manifest
```

The CPU path requires NumPy and Matplotlib. The project does not require a GPU for these checks.
If Tectonic's bundle is not cached and its relay is unavailable, the current
manuscript also compiles with `pdflatex -interaction=nonstopmode -halt-on-error
main.tex`; run it from `paper/` so the relative figure paths resolve.

## 2. Establish the GPU runtime

1. Inspect the actual Kaggle GPU, VRAM, disk, CUDA, Python, Torch, Transformers, PEFT, Accelerate, and Datasets versions.
   - Run `src/kaggle_preflight.py` first and preserve its output under `/kaggle/working`; it does not access credentials.
2. Install a matching CPU or CUDA Torch wheel. Avoid the default PyPI Torch package when it pulls unnecessary CUDA runtimes.
3. Install `transformers`, `peft`, `accelerate`, `datasets`, and `huggingface_hub`.
4. Resolve the public model's immutable revision with `huggingface_hub.model_info("Qwen/Qwen3.5-2B").sha`, record that SHA, and run `src/models/inspect_qwen.py Qwen/Qwen3.5-2B --revision <40-character-commit>`. The inspector uses native Transformers classes, disables remote code, and builds on meta tensors without loading weights.
5. Record the exact model revision, package versions, hardware, and environment variables in a new run manifest.

## 3. Validate Qwen3.5 LoRA compatibility

1. Load the post-trained `Qwen/Qwen3.5-2B` checkpoint first.
2. Enumerate every eligible linear projection in the text backbone.
3. Test PEFT LoRA injection on Gated DeltaNet, gated attention, and FFN projections.
4. Verify trainable parameter counts, factor shapes, forward pass, backward pass, checkpoint save/load, and merge/unmerge behavior.
5. Exclude the vision encoder from the first text-only experiment.
6. Preserve a compatibility patch if PEFT does not handle custom projections.

`src/genetic/torch_adapter.py` now provides an optional native wrapper between
the NumPy evolutionary factors and materialized PyTorch linear-like modules.
Validate it against the pinned Qwen projection classes and PEFT checkpoint
format before using it for model-backed experiments; it does not replace that
compatibility work.
For a no-download preliminary source inventory, run
`python -m src.models.inspect_qwen --local-default`; its manifest is not a
replacement for the pinned checkpoint inspection. The exact command rejects
mutable revision names and records the model revision, library versions, and
module inventory. `python -m src.models.summarize_qwen_inventory` turns an
inventory into rank-linear trainable-parameter costs per projection and
attention/MLP family; package-default values remain planning estimates until
the exact checkpoint config is inspected.

## 4. Audit and materialize data

1. Materialize only the 491-row OpenHands SFT pilot first.
2. Inspect a small materialized sample and pin exact revisions for OpenHands SFT, SWE-Hero, SWE-Zero, and Open-SWE-Traces. Their current card-level schemas and headline license/provenance notes are recorded in `data/dataset_audit.csv`; this is not a substitute for inspecting actual rows.
3. Inspect schemas and licenses for SWE-Gym, SWE-Smith, R2E-Gym, and Nemotron Terminal Corpus.
4. Run repository, commit, issue, task-text, patch, and trajectory duplicate checks before combining data.
5. Build repository-disjoint train, validation, and test splits with `PYTHONPATH=. python -m src.data_splits materialized.jsonl data/manifests/pilot_seed0 --seed 0 --against heldout.jsonl`; the output directory must be new. Preserve split files, row assignments, held-out/input/output hashes, actual proportions, and quarantine counts.
6. Exclude all held-out benchmark tasks, patches, and trajectories from training.
7. Store exact dataset revisions and hashes in `data/manifests/`.

## 5. Build the agent evaluator

1. Select OpenHands or another reproducible harness.
2. Create isolated worktrees or containers per task.
3. Record every prompt, tool call, output, error, duration, token count, and patch.
4. Use executable tests and verifiers as the primary success signal.
5. Integrate `src/evaluation/verifier.py` and `src/agent/trace.py`; the command-level `src.evaluation.evaluate_task` session connects Bubblewrap agent/verifier commands to atomic rollout traces and `ExperimentBudget` counters. `src/orchestration/run_ledger.py` now serializes task attempts, persists measured external charges, and reconciles per-task trace deltas after restart. The initial integration is serial; parallel scheduling and target-runtime exercise remain future work.
6. Add cleanup and reward-hacking checks before large runs.
7. Use and audit `src/evaluation/bubblewrap_task_runner.py` for task processes. It fails closed and separates the writable task tree from the optional read-only verifier harness. Read-only prevents harness mutation, not reads by candidate code running during verification; do not use it to protect secret tests. Require disclosure-safe verifier inputs or a stronger audited separation before relying on hidden tests. `evaluate_task` charges one environment rollout per attempted agent command and one evaluation episode only when a verifier command starts; it does not infer token, teacher, optimizer, or GPU costs. Require `bubblewrap.namespace_probe_passed` from `src.kaggle_preflight` before benchmark commands and complete the reward-hacking audit; the current `run_verifier` remains a bounded host subprocess wrapper, not a filesystem/network sandbox.

## 6. Run controlled baselines

Run at least three seeds for pilots and target five seeds for the core comparison. Keep candidate adapters, rollouts, tokens, optimizer updates, GPU hours, teacher calls, teacher tokens, and evaluation episodes matched with `ExperimentBudget`.

Required order:

1. Untuned base model.
2. Standard SFT plus LoRA.
3. Continued AdamW LoRA.
4. Fixed genetic LoRA.
5. PopuLoRA-style fixed operators.
6. DE/JADE/SHADE or ESSA-style search.
7. EvoPref-style NSGA-II.
8. Teacher-generated SFT only.
9. Teacher-modified training recipe only.
10. Teacher selects fixed operators.
11. Teacher writes and revises operators.

## 7. Integrate teacher APIs

1. Discover available model identifiers and tool APIs inside the target environment.
2. Implement a responder for `TeacherController` without changing its memory or validation contract.
3. Give the teacher only approved tensors, diagnostics, training data, and released experiment results.
4. Persist every proposal, source program, validation result, and outcome.
5. Enforce API-call, token, storage, and GPU-hour budgets.
6. Use `BubblewrapOperatorRunner` for teacher-authored operator execution only if Kaggle supports the required user, PID, and network namespaces; it fails closed otherwise. Record the sandbox/runtime version and limits in the run manifest.

## 8. Analyze and write

1. Compute mean, standard deviation, confidence intervals, paired bootstrap tests, binary paired tests, effect sizes, and corrected multiple comparisons.
2. Report performance and cost together.
3. Include failed operators and negative results.
4. Update the novelty audit if a newly found paper overlaps the proposed contribution.
5. Replace synthetic results in `paper/main.tex` only after real held-out executable-task results exist.
6. Regenerate `paper/todo_register.csv` with `python paper/generate_todo_register.py` after editing manuscript placeholders; use it to track remaining author, run, data, and audit fields.

## Current stopping condition

The project is ready for a GPU-backed Codex session to begin Phase 2. The current CPU results establish the LoRA factorization issue and validate the operator machinery. They do not support claims about coding-agent success or teacher benefit.

