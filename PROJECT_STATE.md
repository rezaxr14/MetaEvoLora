# Project state

Updated 2026-12-08.

## Completed

- Inspected the installed Transformers 5.27.0 default Qwen3.5 configuration on meta tensors. This is not the Qwen3.5-2B checkpoint architecture; its exact model-card/config inventory remains pending. The official repository release announcement is recorded in `research/qwen_checkpoint_audit.md`.
- Added a checkpoint inspector that requires a full immutable repository commit, uses Transformers' native Qwen3.5 config/model classes with remote code disabled, builds on meta tensors, and writes atomically. It has not yet been run against the pinned checkpoint because its model config remains unavailable.
- Started the literature and novelty audit.
- Created a dependency-light LoRA evolution engine that runs on CPU.
- Added synthetic smoke tests for factor-space, effective-weight-space, SVD, mutation, crossover, validation, and archive metadata.
- Added NSGA-II-style Pareto and crowding selection, paired bootstrap confidence intervals, and a JSONL provenance fingerprint audit.
- Added a resumable synthetic population runner with checkpointed generation events and a provenance manifest.
- Added a named fixed mutation/crossover catalog and explicit compute-budget accounting for fair ablations.
- Added bounded subprocess verification, patch syntax checks, timeout handling, and structured rollout traces.
- Added a provider-neutral teacher controller with persistent proposal memory, prompt construction, and sandbox validation.
- Ran a 50-seed synthetic tensor-space benchmark across all 12 fixed operators and generated an aggregate report.
- Ran a 1,000-seed LoRA basis-invariance experiment comparing direct factor, effective-weight, and SVD crossover.
- Generated publication figures for fixed-operator improvement and crossover basis sensitivity.
- Consolidated the CPU findings into the LaTeX manuscript and a machine-readable results table.
- Added IMPLEMENTATION_PLAN.md, CODEX_HANDOFF.md, the original project brief, self-contained tests, and a compiled PDF paper for handoff.
- Checkpoints now persist full adapter factors and RNG metadata, and a Markdown report generator summarizes pilot runs.
- Recorded the current environment. No CUDA device is visible and Torch, Transformers, PEFT, Accelerate, and Datasets are not installed.
- Added a credential-safe Kaggle preflight collector for runtime versions, GPU/CUDA, and disk availability; added Kaggle run instructions.
- Corrected provenance-audit behavior for missing fields and case-sensitive patches; field-level duplicate counts are now reported.
- Added EGPO to related work and narrowed the provisional novelty boundary to external teacher-authored operator revision and coding-agent execution fitness.
- Rechecked current Hugging Face dataset cards and recorded schemas, source lineages, row counts, and storage constraints for the four trajectory corpora. Materialized-row inspection, immutable revisions, and leakage checks remain pending.
- Expanded the manuscript to a 31-page text body through the appendices, followed by references and a separate generated-figure gallery; added full methods, data and evaluation protocol, analysis plan, CPU results, and appendices with explicit missing-run placeholders.
- Added a result-table generator and corrected the aggregate report generator, which previously emitted only one operator per family.
- Made the fixed `subspace_rotation` mutation and `svd_subspace` crossover distinct operations, then reran the 50-seed synthetic benchmark and 1,000-seed basis-invariance diagnostic. Updated reports, machine-readable tables, figures, and the paper from those reruns.
- Hardened the CPU adapter API to reject invalid rank, alpha, dropout, factor dimensions/dtypes, and non-finite or out-of-range mutation/crossover parameters before tensor operations.
- Tightened compute-budget accounting so discrete counts accept only whole-number values and all initialized counters/limits are validated for type, finiteness, and non-negativity.
- Teacher-controller postconditions now independently verify runner output keys, factor pairs, shapes, floating dtypes, and finiteness; injected runners receive copies of the input factors.
- The teacher controller now also validates input factor mappings before invoking an operator runner: module keys, non-empty matrix shapes, floating dtypes, finite values, and a shared A/B rank are required. This change has only had syntax compilation; runtime behavior remains unverified.
- Made the synthetic pilot checkpoint resumable with the actual NumPy generator state, archived records, configuration checks, atomic writes, and deterministic migration from the earlier checkpoint format.
- Checkpoint restore now validates saved population length, adapter module keys, factor dimensions, dtypes, and tensor finiteness against the run configuration.
- Hardened bootstrap analysis inputs to reject invalid sample counts, confidence levels, non-finite values, and mismatched paired observations.
- Hardened Pareto and crowding selection to validate objective definitions and finite fitness values, and to reject fractional population sizes.
- Structured rollout traces now protect reserved event fields, reject non-finite JSON values, and write records atomically.
- Verifier subprocess handling now streams only bounded stdout/stderr tails and kills the entire process group on POSIX timeouts.
- Rechecked DARWIN v1 vs. its substantially rewritten v2 implementation and OPAL's active repository; separated the v1 paper from v2 software, added pinned repository citations, and narrowed the novelty statement around these close precedents.
- Dataset JSONL audit now rejects valid non-object JSON records with file and line context before fingerprinting.
- Teacher proposal memory now validates JSONL objects with line-specific errors and atomically replaces its persisted history on append, rejecting non-finite JSON values.
- Random adapter construction now validates module shape mappings, positive integer dimensions, adapter specs, and integer seeds before allocating tensors.
- Adapter validation now checks container/type invariants, and archive insertion rejects invalid generations and non-finite or malformed fitness metrics before recording results.
- Layer-selective mutation now treats a zero module fraction as a true no-op.
- Synthetic benchmark reporting now rejects malformed CSV schemas, duplicate seed/operator pairs, inconsistent operator families, and non-finite or negative runtime values with row context.
- The CPU operator benchmark now rejects non-positive/non-integer seed counts and atomically replaces its CSV output after completing all runs.
- Synthetic pilot reporting now validates result JSON and event/score fields before summarizing, and writes the report atomically.
- The resumable CPU runner now rejects negative seeds before initialization and normalizes integral scalar inputs.
- Restored and newly added adapter archive records now share validation for non-negative seeds/generations, finite fitness, metadata, and module names.
- Figure generation now validates CSV schemas and balanced seed coverage, rejects duplicate/non-finite rows, and replaces image outputs atomically.
- Expanded the synthetic fixed-operator diagnostic to 100 seeds and regenerated its CSV report, manuscript table source, and review figure; model-backed claims remain unchanged.
- The manuscript table generator now rejects duplicated/unbalanced rows, inconsistent operators, non-finite measurements, and inconsistent improvement calculations before atomically writing CSV and LaTeX outputs.
- Added a fail-closed Linux Bubblewrap operator runner with network/PID/user namespaces, a minimal read-only runtime mount, private input/output mounts, array validation, wall-clock and resource limits; Kaggle namespace availability remains to be confirmed.
- Teacher proposal validation records now include the Bubblewrap version, executable path, namespace configuration, and resource limits when the supplied runner exposes a manifest.
- Kaggle preflight now records Bubblewrap version and probes whether its required namespaces can launch a read-only `/usr/bin/true` process; the probe result remains pending on the target runtime.
- Added a streaming JSONL split materializer that keeps normalized repositories together, quarantines rows without repository metadata, checks exact task/commit/patch overlap across partitions, and records deterministic assignments, row hashes, and file hashes. It has not been run because no dataset rows are materialized.
- Extended the split materializer with an optional fail-closed held-out file audit; any repository/task/commit/patch overlap blocks publication and is recorded in the manifest when there is no overlap.
- Hardened the basis-invariance diagnostic to reject invalid seed counts and atomically replace its CSV output, matching the fixed-operator benchmark's reproducibility behavior.
- Ran a 100-seed CPU sweep over seven invertible basis condition numbers and three crossover operators (2,100 rows); factor interpolation became increasingly representation-sensitive, while effective/SVD crossover differences stayed near input reconstruction precision. Added a generated table and figure; results remain synthetic tensor diagnostics only.
- Rebuilt the manuscript with the condition-sweep results and review figures. With the contents set to section depth, the compiled PDF is 37 pages total: approximately 28 pages of main text and appendices, two reference pages, then a four-page gallery excluded from the approximately 30-page manuscript target; the final LaTeX pass has no undefined citation/reference warnings.
- Added a CPU artifact-manifest generator covering source scripts, experiment CSVs, summary tables, figures, bibliography audit, runtime versions, source commit, and the compiled paper.
- Inspected the public PopuLoRA work-in-progress implementation at pinned commit `f6d12af816e303cc5049d0eae88cdced6cca13b8`; recorded its teacher/student population abstraction and fixed operator registry as software evidence, separate from the paper's primary methods and results.
- Added a deterministic CSV generator for manuscript `\todo{}` placeholders, recording source file, line, and requested value/prose so remaining submission edits can be tracked without broadening empirical claims.
- Added a reproducible 100-seed mutation-operator interval figure to the end-of-paper review gallery, plus a List of Figures for navigation; the compiled manuscript is 37 pages total and the gallery remains outside the approximately 30-page text target.

## In progress

- The latest PDF is 38 pages total: approximately 30 pages through the appendices, two reference pages, and six post-reference generated review-gallery pages. The latest gallery figure visualizes default-config rank-linear LoRA parameter costs and explicitly retains the checkpoint-specific TODO. The TODO register contains 89 nonempty placeholders, including that inventory item.

- Compare the preliminary Transformers-default text-backbone inventory against the exact Qwen3.5-2B checkpoint config when that config is available.
- Audit dataset schemas, provenance, licenses, and repository-disjoint splits.
- Confirm a reproducible CPU-only Torch/Transformers workflow for model inspection. Torch 2.15.0+cpu, Transformers 5.27.0, PEFT 0.22.0, and Accelerate 1.16.0 are installed in a disposable `/tmp` virtual environment; the project's default interpreter remains lightweight, and the exact target Qwen config is not available.
- Run the new preflight first when Kaggle becomes available, then pin packages to its preinstalled CUDA/PyTorch image.
- Materialize only the small SFT pilot after schema and overlap checks.
- Implement the agent harness and controlled evaluation runner.
- Connect the Bubblewrap task-process runner to the eventual agent/tool loop and immutable benchmark verifier, then confirm namespace support and audit reward-hacking controls on Kaggle.
- Integrate real model/tool providers and benchmark task definitions with the new command-level session orchestration; no such provider or task dataset is configured yet.

## Blockers and assumptions

- No GPU or model weights are present in this CPU workspace, so no claim about training quality or coding-task performance is made here.
- The current executable verifier provides patch checks and bounded subprocess output/time handling, but it is not a filesystem/network sandbox. Use the new `BubblewrapTaskRunner` for repository-task processes only after confirming target namespace support and completing the harness audit; `BubblewrapOperatorRunner` remains scoped to teacher-authored tensor operators.
- Added `BubblewrapTaskRunner` with fail-closed network/user/PID namespaces, bounded process resources/output, a writable task mount, and an optional separate read-only verifier harness mount. Read-only protects harness integrity but not confidentiality: candidate code executed during verification can read harness files. Use disclosure-safe verifier inputs unless a stronger audited separation is implemented. Patch syntax validation now disables Git external diff/fsmonitor hooks, discards unbounded whitespace-check output, rejects symlink/out-of-tree/non-regular Python source paths, and caps source reads at 4 MiB per file and 16 MiB total. Target-runtime namespace support and end-to-end harness auditing remain pending.
- Added `src.evaluation.evaluate_task` to connect agent and verifier commands with atomic rollout traces and experiment-budget accounting. Its initial checkpoint persists the charged rollout budget before command launch, so interrupted attempts remain visible for reconciliation. It records only command attempts and verifier episodes that it can observe; model tokens, GPU time, training updates, and teacher cost remain unmeasured. This integration has not been exercised on the target runtime.
- Added `RunBudgetLedger` for serial run-level accounting. It persists intent before a task, reconciles per-task trace deltas idempotently after restart, hashes completed traces, enforces configured limits, and records measured external cost charges. Ledger and trace paths must be outside the writable task and verifier directories. Atomic ledger replacement now also fsyncs the containing directory where supported for rename durability. The module has only had syntax compilation and whitespace checks; runtime exercise, parallel scheduling, and target-runtime integration remain pending.
- Added an optional native PyTorch bridge for injecting NumPy evolutionary factors into materialized linear-like modules with `alpha / rank` scaling and trainable adapter weights. Injection now constructs every wrapper before freezing base parameters, preventing a wrapper-construction failure from leaving some unwrapped layers frozen. It has not been smoke-exercised or validated against Qwen3.5 projections or PEFT serialization.
- Added an offline Transformers-default Qwen3.5 module inventory mode that runs on meta tensors without downloading weights. Transformers 5.27.0's default config contains 32 text layers, 248 text linear projections, and 110 vision linear projections. Its output is explicitly marked as package defaults, not the target 2B checkpoint inventory.
- Added a deterministic report generator for the parameter cost per LoRA rank by default-config text projection and block family, plus family and overall totals; it does not assume a rank or claim target-checkpoint counts.
- Extended the repository-disjoint split manifest schema to record realized split proportions, deviations from requested ratios, and the quarantined fraction after repository grouping. Split JSONL/assignment files, the temporary directory, and the final parent directory are now fsynced around atomic publication for crash durability.
- Added a Kaggle handoff example with complete splitter arguments and documented the strict repository-level held-out overlap policy and emitted files.
- The current operator implementation is a research baseline. It does not claim faithful reproduction of PopuLoRA, EvoPref, or any other paper until their full methods and code are checked.
- Teacher API identifiers and endpoints are intentionally unresolved until the execution environment exposes them.
- Direct arXiv/ACL/Crossref requests remain blocked, so some bibliography metadata is still flagged. DARWIN v2 and OPAL software repositories were independently inspected through GitHub at pinned commits; this does not replace verification of full paper metadata or experiments.

