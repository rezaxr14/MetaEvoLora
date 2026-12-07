# Kaggle run preparation

The first cell in a Kaggle session should capture the runtime before changing
packages or downloading model files:

```python
import sys
sys.path.insert(0, "/kaggle/input/metaevolora")  # adjust to the attached source location
from metaevolora.src.kaggle_preflight import collect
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
python -m metaevolora.src.kaggle_preflight --output /kaggle/working/kaggle_preflight.json
```

The report records package versions, CUDA and GPU details, and available disk
space. It records only the presence of a few Kaggle runtime markers; it never
reads or prints environment variable values, API tokens, or Kaggle secrets.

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
