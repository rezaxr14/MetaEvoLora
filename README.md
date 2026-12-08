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


The fixed operator catalog is in `operators/fixed/catalog.py`. Budget accounting is in `src/orchestration/budget.py` and tracks candidate adapters, rollouts, tokens, updates, GPU time, teacher calls, and evaluation episodes.

The local verifier API is in `src/evaluation/verifier.py`. It runs task commands with a bounded timeout and records executable outcomes. `src/agent/trace.py` stores tool and verifier events for later fitness analysis.

Before changing packages in a Kaggle session, capture the runtime with `python -m src.kaggle_preflight --output /kaggle/working/kaggle_preflight.json`. See `kaggle/README.md` for notebook usage and the credential-safe workflow.

Teacher integration is provider-neutral in `src/teacher/controller.py`. A responder can later wrap any approved model API without changing memory, prompt, or validation behavior.


The complete original project brief is preserved in `docs/ORIGINAL_PROJECT_BRIEF.txt`.
