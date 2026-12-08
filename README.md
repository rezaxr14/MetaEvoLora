# MetaEvoLoRA

This repository is an executable research scaffold for testing teacher-directed evolution of LoRA adapters on coding-agent tasks.

The first implementation is dependency-light. The genetic engine runs with NumPy and can be tested on synthetic adapters without a GPU. Optional model, dataset, and agent integrations are isolated behind configuration files and will use Transformers, PEFT, Hugging Face Datasets, and an agent harness when those packages and credentials are available.

## Current status

Phase 0 has been started. The literature audit records the closest prior work and the novelty boundary. The adapter engine includes fixed mutations, crossovers, validation, archive metadata, and a restricted teacher-operator loader. Full Qwen3.5 training and executable SWE task evaluation require a GPU environment and the corresponding model, dataset, and agent dependencies.

Install the required CPU dependencies and run the smoke tests with:

```bash
python -m pip install -r requirements-cpu.txt
python -m unittest discover -s tests -v
```

Run a synthetic evolution pilot with:

```bash
python -m src.orchestration.synthetic_pilot --seed 0
```

Run the resumable pilot and produce a report with:

```bash
python -m src.orchestration.runner --generations 3 --population-size 4 --seed 0 --output experiments/results/resumable_pilot.json
python -m src.statistics.report experiments/results/resumable_pilot.json reports/synthetic_pilot.md
```

The optional model stack should use a CPU-only Torch wheel in CPU environments to avoid pulling CUDA runtimes:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers peft accelerate huggingface_hub
```

`src/genetic/torch_adapter.py` is an optional bridge from the NumPy
evolutionary `Adapter` representation to materialized PyTorch projection
modules. It injects trainable factors, freezes base-layer parameters by
default, applies LoRA's `alpha / rank` scaling and dropout, and exports factors
back to the NumPy format. The bridge does not import from the core genetic
package, so users without Torch can continue using the CPU evolutionary code.
Target model compatibility, checkpoint interoperability, and full Qwen
injection still require validation against the selected model revision; the
bridge is implementation scaffolding and has not yet been exercised on a
Qwen3.5 checkpoint.


The fixed operator catalog is in `operators/fixed/catalog.py`. Budget accounting is in `src/orchestration/budget.py` and tracks candidate adapters, rollouts, tokens, updates, GPU time, teacher calls, and evaluation episodes.

The local verifier API is in `src/evaluation/verifier.py`. It runs task commands with a bounded timeout and records executable outcomes. `src/agent/trace.py` stores tool and verifier events for later fitness analysis.

Before changing packages in a Kaggle session, capture the runtime with `python -m src.kaggle_preflight --output /kaggle/working/kaggle_preflight.json`. The report includes Bubblewrap version and a bounded probe that launches only `/usr/bin/true` with the required namespaces and read-only system libraries; it does not pass the current environment to the probe or run project/generated code. See `kaggle/README.md` for notebook usage and the credential-safe workflow.

After regenerating the CPU diagnostics, tables, figures, and PDF, run `python -B -m src.orchestration.cpu_reproduction_manifest` to write SHA-256 hashes, runtime versions, source commit, and reproducible commands for the paper's CPU evidence. The `-B` flag avoids including temporary bytecode files in the clean-tree record.

Teacher integration is provider-neutral in `src/teacher/controller.py`. A responder can later wrap any approved model API without changing memory, prompt, or validation behavior.

Teacher-generated operators can be executed through `src/teacher/bubblewrap_runner.py` by passing a `BubblewrapOperatorRunner` instance as `TeacherController.operator_runner`. This Linux-only executor requires Bubblewrap user, PID, and network namespaces; it fails closed if Bubblewrap cannot establish them. It mounts the Python runtime read-only, exposes only temporary operator inputs/outputs, and applies CPU, memory, file-size, and wall-clock limits. Validation records include the Bubblewrap version, executable path, namespace configuration, and resource limits. The in-process `run_operator` helper in `src/teacher/sandbox.py` is only a preflight utility and must not be used for generated code. Bubblewrap still relies on the host kernel and must be checked in Kaggle before use; it is not an absolute defense against kernel vulnerabilities.


The complete original project brief is preserved in `docs/ORIGINAL_PROJECT_BRIEF.txt`.
