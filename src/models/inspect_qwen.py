"""Inspect Qwen3.5 modules when optional Transformers dependencies are installed."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def inspect(model_id: str = "Qwen/Qwen3.5-2B") -> dict:
    try:
        from transformers import AutoConfig, AutoModelForCausalLM
        from accelerate import init_empty_weights
    except ImportError as exc:
        raise RuntimeError("install transformers, accelerate, and torch before model inspection") from exc
    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    # The inventory needs module structure and dimensions, not parameter values.
    # Keep the randomly initialized model on meta to avoid allocating billions
    # of parameters just to inspect layer names and projection shapes.
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    modules = []
    for name, module in model.named_modules():
        if hasattr(module, "in_features") and hasattr(module, "out_features"):
            modules.append({"name": name, "in_features": module.in_features, "out_features": module.out_features, "class": type(module).__name__})
    return {"model_id": model_id, "model_type": config.model_type, "hidden_size": getattr(config, "hidden_size", None), "num_hidden_layers": getattr(config, "num_hidden_layers", None), "linear_modules": modules}


if __name__ == "__main__":
    model_id = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3.5-2B"
    manifest = inspect(model_id)
    path = Path("experiments/results/qwen_architecture_manifest.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
