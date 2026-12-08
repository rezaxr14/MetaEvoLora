# Research log

## 2026-12-05

- Read the project brief and began with the mandated novelty gate.
- Searched the listed papers and adjacent work. No source found in the initial search demonstrates the complete combination of an external frontier LLM that writes and revises executable LoRA tensor operators, coding-agent execution fitness, and persistent iterative operator improvement.
- Found close prior art. NoRA evolves LoRA populations with fixed customized crossover and mutation on creative-writing tasks. PopuLoRA uses fixed same-rank LoRA mutations and crossovers in self-play with verifiable rewards. EvoPref uses NSGA-II and an archive over LoRA adapters for multi-objective alignment. DARWIN and OPAL show agent-authored or agent-rewritten executable optimization code, but the retrieved descriptions do not establish direct LoRA tensor evolution for coding agents.
- Official Qwen3.5-2B model metadata reports a 2B multimodal model, 24 language layers, hidden size 2048, a hybrid Gated DeltaNet and gated-attention layout, and FFN intermediate size 6144.
- Environment inspection found no NVIDIA GPU and no Torch, Transformers, PEFT, Accelerate, or Datasets installation. The CPU engine is therefore the first runnable milestone.


- Added Pareto/crowding population selection, bootstrap confidence intervals, and a JSONL deduplication fingerprint tool.
- Attempted to install the optional model stack. The default PyPI Torch package pulled large CUDA dependencies and exhausted the installer transaction. The README now documents the CPU-only Torch index command.

- Fixed checkpoint resume to restore full population tensors instead of regenerating parents. Added a report generator with bootstrap intervals and generation-level operator summaries.

- Added the fixed operator catalog and budget accounting needed to compare teacher-authored operators against controlled baselines.

- Added the execution-feedback layer. Verifiers now record pass/fail, timeout, duration, output, patch validity, and structured rollout events.

- Added provider-neutral teacher control. Proposals are persisted as JSONL records and validated against approved adapter factors before they can enter an experiment.

- Ran 50 seeds across the fixed operator catalog. Effective-space interpolation and factor interpolation were stable in this synthetic diagnostic, while extrapolative crossover was the most destructive. These results are operator diagnostics only and are not model capability evidence.

- The 1,000-seed basis test found mean effective offspring differences of about 9.18e-3 for direct factor interpolation and about 1.52e-9 for effective-weight and SVD crossover after equivalent orthogonal reparameterizations.

- Generated PNG figures from the benchmark CSVs for inclusion in the manuscript.

- Consolidated the synthetic findings into paper/main.tex and paper/tables/cpu_operator_results.csv with explicit limitations.

- Prepared a self-contained Codex handoff with implementation plan, current state, original brief, tests, figures, results, and compiled paper.

## 2026-12-08

- Added a Kaggle runtime preflight collector for package/CUDA/GPU/disk manifests. It records only the presence of Kaggle runtime markers and does not read secret values.
- Hardened JSONL provenance fingerprints: missing metadata no longer creates false duplicate collisions, patch case is preserved, and the report now includes field-level duplicate counts.
- Added an explicit Kaggle run-preparation note describing preflight capture before package changes and safe credential handling.
- Expanded the literature audit with EGPO, an under-review bilevel LoRA evolution submission using fixed SVD-stratified Differential Evolution plus GRPO on math reasoning. This narrows novelty claims to teacher-authored operator revision and coding-agent execution fitness; its methods and code still need independent verification.
- Rechecked current Hugging Face cards: documented the top-level schemas and lineage for the 491-row OpenHands pilot, 34,269-row SWE-Hero, 318,115-row SWE-Zero, and Open-SWE-Traces. The latter's card/page counts differ (489k for the named v2.0 configuration vs. 1,138,945 total rows) and the full corpus is 97.9 GB; SWE-Zero is 12.2 GB, above the current storage cap. Both require selective streaming, and source/task overlap remains a hard gate.
- Wrote and compiled the full manuscript with a 31-page text body and a separate three-page review gallery of generated figures. Added explicit `\todo{}` fields for run results and unresolved bibliographic metadata; pushed the manuscript milestone.
- Fixed the CPU operator summary report so it contains all 12 catalog rows, then regenerated the Markdown report and structured CSV table.
- Audited the operator implementations and found that `subspace_rotation` duplicated Gaussian mutation in effective-weight space and `svd_subspace` duplicated effective interpolation. Replaced them with a retained-left-subspace rotation and component-wise SVD inheritance, reran all 50 benchmark seeds and 1,000 basis-change seeds, and regenerated the associated report and figures. The revised SVD crossover is basis-invariant in the tested orthogonal reparameterizations but does not improve the synthetic target objective at the mean.
- Direct metadata requests to arXiv, ACL Anthology, and Crossref were blocked by the workspace network tunnel (HTTP 403); the paper keeps explicit bibliography-verification placeholders rather than filling unknown author metadata.
- Added early validation for adapter specs and operator hyperparameters so malformed ranks, scales, dropout, dtypes, and NaN values fail with clear errors.
- Tightened experiment-budget validation: discrete event/token counters must be integers, GPU hours may be fractional, and invalid constructor state is rejected before accounting begins.
- Added controller-level validation after teacher-operator execution, so even an injected runner must return finite floating-point factors with the original module keys and shapes.
- Hardened synthetic-pilot resume state: checkpoint writes are atomic; the RNG bit-generator state and cumulative archive are persisted; incompatible run configurations are rejected; and the previous checkpoint format has a deterministic migration path.
- Added restore-time checks for checkpoint population size and adapter module/factor shapes against the configured synthetic model.
- Hardened bootstrap helpers so malformed or non-finite analysis inputs stop with actionable errors instead of producing invalid intervals.
- Added input validation to Pareto-front, crowding-distance, and NSGA-II selection so missing/non-finite objectives fail clearly and selection size remains an integer count.
- Hardened trace recording against reserved-field overrides and incomplete writes, with strict JSON serialization for finite numeric values.
- Updated the executable verifier to avoid unbounded in-memory output capture and clean up descendant processes on POSIX timeout.
- Compared official DARWIN and OPAL GitHub sources at pinned commits. Distinguished the DARWIN v1 nanoGPT paper from the v2 rewrite, which describes LoRA recipe evolution and coding/math/reasoning fitness; recorded OPAL's in-training optimizer-program rewriting and its stated non-sandbox safety model. Updated the related-work prose, comparison table, bibliography, literature matrix, and novelty audit to narrow claims accordingly.
- Tightened dataset audit JSONL parsing to report the file and line when a record is valid JSON but not an object.
- Made teacher proposal memory loading strict and append writes atomic, including strict JSON serialization for finite values.
- Added early validation and integer normalization for synthetic adapter shape dimensions and seeds.
- Hardened adapter container checks and archive insertion so malformed generations or invalid fitness values cannot enter synthetic result records.
- Corrected layer-selective mutation so `fraction=0` selects no modules and leaves all factor tensors unchanged.
- Hardened benchmark report ingestion so duplicate seed/operator rows can no longer silently overwrite paired-comparison values.
- Added positive seed-count validation and atomic CSV replacement to the CPU operator benchmark runner.
- Added schema/value checks and atomic output for synthetic pilot summary reports.
- Tightened resumable-runner input validation for non-negative seeds and integral count types.
- Added archive record validation at construction/restore so malformed historical fitness and adapter metadata are rejected before resume.
- Hardened publication figure generation against malformed, duplicate, unbalanced, and non-finite CSV input and made PNG writes atomic.
- Expanded the synthetic target-distance benchmark from 50 to 100 seeds. Factor interpolation and effective interpolation remained positive on all 100 seeds; component-wise SVD crossover had a descriptive interval spanning zero; extrapolative crossover remained negative on all seeds. Updated the manuscript abstract/results, generated table source, report, and review figure. These remain synthetic tensor diagnostics only.
- Added validation to the table-generation pipeline for balanced seed coverage, duplicate rows, finite values, and the reported improvement identity; CSV and LaTeX outputs are now atomically replaced.
- Added a Bubblewrap-backed teacher-operator executor that isolates filesystem/network namespaces and applies resource limits. It deliberately fails closed if Bubblewrap is unavailable or its namespaces cannot be created; the target Kaggle runtime still needs a capability preflight.
- Added JSON-safe sandbox identity and limit metadata to teacher validation records so proposal outcomes carry the executor version and configuration.
- Extended the Kaggle preflight to report Bubblewrap version and required namespace capability using a bounded read-only no-op process.
- Added a deterministic repository-disjoint split utility with quarantine, cross-partition exact-leakage checks, and a hash-backed manifest plus row-assignment sidecar; no split output was created because the workspace has no materialized dataset rows.
- Aligned the basis-invariance diagnostic's seed validation and atomic CSV output with the fixed-operator benchmark.
- Ran a 100-seed, seven-condition basis sweep across factor interpolation, effective-update interpolation, and SVD-subspace crossover. Factor interpolation mean relative offspring difference increased from 1.0065 at condition 1 to 17.3016 at condition 100; at condition 100 the other operators measured 1.04e-6 and 1.45e-6, near the 9.99e-7 mean parent reconstruction error. Generated the analysis table and review figure. These are synthetic finite-precision diagnostics, not model-utility evidence.
- Rebuilt the manuscript PDF with the condition-sweep results and review figure. Current page map is 37 pages total (approximately 28 pages of main text/appendices, two reference pages, four review-gallery pages). The final LaTeX pass has no unresolved citation/reference warnings. Current arXiv, Crossref, and ACL endpoints returned HTTP 403, so unresolved bibliography metadata remains marked for audit rather than being inferred.
- Added a CPU reproduction manifest generator to tie tracked experiment inputs and derived paper artifacts to source/runtime metadata and SHA-256 hashes.
- Added optional fail-closed held-out comparison to the JSONL splitter. It hashes and records the held-out input and blocks publication on exact repository/task/commit/patch overlap.
- Added a 100-seed mutation-operator forest plot generated from the tracked CPU benchmark, placed in the paper's post-references figure gallery, and added a List of Figures. Rebuilt the PDF at 37 pages total; generated gallery pages remain excluded from the text/appendix target.
- Reduced contents depth to section level to bring the non-gallery manuscript closer to its approximately 30-page target while retaining the List of Figures and all appendix sections. Rebuilt the 37-page PDF and confirmed the final LaTeX pass resolves citations and references.
- Audited the public third-party PopuLoRA WIP implementation at pinned commit `f6d12af816e303cc5049d0eae88cdced6cca13b8`. The inspected code provides LoRA teacher/student population abstractions and a fixed built-in mutation/crossover registry, including SVD and distillation operators; no LLM-authored operator code or coding-agent repair fitness is documented in that snapshot. Added it as a software reference and kept its implementation evidence distinct from the paper's still-unverified primary metadata and empirical claims.
- Added `paper/generate_todo_register.py` to create a deterministic CSV inventory of every manuscript placeholder with file and line references. This supports bounded finalization after dataset, GPU, author, and bibliography details are available.
- Corrected the threat-control prose to distinguish required future benchmark safeguards from verified implementation: the current verifier bounds subprocess time/output and checks patches, while the Bubblewrap runner is only for teacher-authored tensor operators and does not sandbox repository-task commands. Added this task-sandbox gap to the implementation backlog.
- Added a fail-closed Bubblewrap task-process runner with network/user/PID namespaces, resource and output bounds, separate writable task and read-only verifier-harness mounts, and no host-execution fallback. The runtime namespace and full reward-hacking audit remain pending; no task dataset or model-backed agent run was attempted.
- Added command-level `evaluate_task` orchestration to connect the Bubblewrap runner, atomic rollout trace, and experiment budget. It charges agent attempts and verifier starts separately and leaves unobserved model/training/teacher/GPU costs untouched. Provider integration and target-runtime execution remain pending.
- Persisted the budget snapshot in the first session trace checkpoint before launching the agent command, preserving the charged rollout if controller execution is interrupted; added the same snapshot to the agent result event for accounting audit.
- Added strict per-task budget recovery from persisted trace snapshots, including cumulative counter monotonicity and schema checks; a future batch controller still needs run-level queue reconciliation.
- Added optional `TorchLoRALinear` wrappers plus inject/export helpers to connect the NumPy evolutionary adapter representation to materialized PyTorch modules. The wrapper applies `alpha / rank` scaling and freezes base parameters by default; Qwen-specific, PEFT, and checkpoint compatibility remain unaudited.
- Installed Torch 2.15.0+cpu, Transformers 5.27.0, PEFT 0.22.0, Accelerate 1.16.0, and Hugging Face Hub 2.6.0 in a disposable `/tmp` venv. Generated a meta-tensor inventory from Transformers' default Qwen3.5 config: 32 text layers, 248 text linear projections, and 110 vision linear projections. This is package-default software evidence, not the exact 2B checkpoint config; model-card/config retrieval remains unavailable in this environment.
- Added a reproducible per-projection LoRA parameter-cost report expressed per rank from the default inventory. It groups identical projection shapes, reports linear-attention/full-attention/MLP subtotals, and computes rank-linear coefficients, with checkpoint-exact status carried through from the source inventory.
- Updated repository-disjoint split manifests to include actual row proportions after whole-repository assignment, their absolute deviations from requested proportions, and the fraction quarantined for missing repository identifiers.
- Added an executable Kaggle data-split command and clarified that held-out repository intersection blocks candidate rows under the strict leakage policy.
- Added a generated rank-linear LoRA parameter-cost figure for the three text block families in the Transformers 5.27.0 default Qwen3.5 configuration. The caption and chart label it as planning evidence, not the exact 2B checkpoint or training results. Rebuilt the PDF at 38 pages: pages 1–30 contain the manuscript and appendices, pages 31–32 references, and pages 33–38 the post-reference review gallery. The final LaTeX pass resolves citations and references.
- Regenerated the manuscript TODO register after adding the caption-level placeholder for the pinned Qwen3.5-2B architecture inventory; the register now contains 89 nonempty placeholders, including this new checkpoint-specific item.
- Checked the official Qwen repository README at pinned commit `2ea10dc725823bf7c3e21ce8557cbe15245132ae`; it confirms Qwen3.5-2B release availability through the model collections but contains no checkpoint config or architecture dimensions. Recorded the source and evidence boundary in `research/qwen_checkpoint_audit.md`.
- Hardened exact Qwen3.5 inventory generation to require a full immutable model revision, use the native Transformers Qwen3.5 conditional-generation class on meta tensors, reject non-Qwen3.5 configs, disable remote code, and atomically write output. Added the Kaggle follow-up command; pinned checkpoint retrieval and end-to-end inspection remain pending model-hub access.
- Re-ran the installed-package default inventory after adding explicit `model_revision: null` metadata. It still reports 32 text layers, 248 text linear projections, and 110 vision projections; the derived per-rank CSV was unchanged. This remains a Transformers-default diagnostic, not checkpoint evidence.
- Updated the implementation and Kaggle handoff plans to resolve the public model's current commit SHA, record it, and pass it explicitly to the exact-config inspector.
- Added a serial `RunBudgetLedger` that persists task intent, reconciles per-task trace counter deltas after restart, hashes reconciled traces, enforces limits, and records measured external charges. `evaluate_task` now records the pre-attempt budget snapshot needed for that reconciliation; Kaggle documentation describes the recovery path. Only Python syntax compilation was performed; no runtime tests were run. Parallel controllers and target-runtime exercise remain pending.
- Hardened accounting-file placement: ledger creation for a task now requires protected workspace/harness roots and rejects a ledger or trace stored beneath either, while `evaluate_task` also rejects trace paths inside those mounts even without the run ledger.
- Added pre-execution factor validation in `TeacherController` so an operator runner receives only non-empty finite floating-point matrices with matching A/B and shared module ranks.
- The controller validation change received Python syntax compilation and `git diff --check`; no tests were run.
- Improved run-ledger crash durability: after writing and syncing the temporary JSON file, atomic replacement now also fsyncs the containing directory so the rename is durable on filesystems that support directory fsync. This change received syntax compilation and `git diff --check` only; runtime tests were not run.
- Made PyTorch adapter injection avoid partial freeze side effects if wrapper construction fails: all replacement wrappers are now built first, then the selected base parameters are frozen before module replacement. Only syntax compilation and `git diff --check` were performed; runtime tests and Qwen/PEFT compatibility checks remain pending.
- Clarified a task-runner security boundary across the source docstring, Kaggle handoff, implementation plan, project state, and paper limitations: the read-only verifier mount protects harness integrity but candidate code in the verifier process can still read harness files. Secret tests require a stronger audited separation; no benchmark execution was performed.
- Hardened host-side patch validation against candidate-controlled repository paths: Git external diff and fsmonitor hooks are disabled; Python paths must resolve within the task tree and be singly-linked regular files; and syntax-check reads are bounded to 4 MiB per file/16 MiB total. Only syntax compilation and `git diff --check` were run; tests and benchmark commands remain unrun.
- Bounded the Git whitespace-check output in patch validation by discarding command output and returning a fixed error message on failure; repository detection retains only Git's fixed, short status value.
- Strengthened data-split publication durability: flush and fsync each generated split/assignment file, fsync the staging directory, atomically rename the finished bundle, then fsync its parent directory. This is syntax-only reviewed; no split was materialized because no dataset rows are present.
