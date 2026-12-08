"""Inspect Qwen3.5 modules when optional Transformers dependencies are installed."""

from __future__ import annotations

import json
import argparse
import importlib.metadata
import os
import re
import tempfile
from pathlib import Path


def inspect(model_id: str = "Qwen/Qwen3.5-2B", *, revision: str) -> dict:
    """Inventory a pinned Qwen3.5 repository revision without loading weights.

    A full immutable commit is required so the saved module inventory can be
    tied to the model configuration used by an experiment. Remote repository
    Python code is never trusted or executed.
    """
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("revision must be a full 40-character lowercase commit SHA")
    try:
        from accelerate import init_empty_weights
        import torch
        import transformers
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
    except ImportError as exc:
        raise RuntimeError("install transformers, accelerate, and torch before model inspection") from exc
    config = Qwen3_5Config.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=False,
    )
    if config.model_type != "qwen3_5":
        raise ValueError(
            f"expected the native Qwen3.5 config, got model_type={config.model_type!r}"
        )
    # The inventory needs module structure and dimensions, not parameter values.
    # Keep the randomly initialized model on meta to avoid allocating billions
    # of parameters just to inspect layer names and projection shapes.
    with init_empty_weights():
        model = Qwen3_5ForConditionalGeneration(config)
    modules = []
    for name, module in model.named_modules():
        if hasattr(module, "in_features") and hasattr(module, "out_features"):
            modules.append({
                "name": name,
                "in_features": int(module.in_features),
                "out_features": int(module.out_features),
                "class": type(module).__name__,
            })

    text_prefix = "model.language_model."
    vision_prefix = "model.visual."
    text_modules = [module for module in modules if module["name"].startswith(text_prefix)]
    vision_modules = [module for module in modules if module["name"].startswith(vision_prefix)]
    return {
        "model_id": model_id,
        "model_revision": revision,
        "config_source": "pinned_model_repository",
        "checkpoint_config_exact": True,
        "transformers_version": transformers.__version__,
        "accelerate_version": importlib.metadata.version("accelerate"),
        "torch_version": torch.__version__,
        "model_type": config.model_type,
        "text_model_type": config.text_config.model_type,
        "text_hidden_size": config.text_config.hidden_size,
        "text_num_hidden_layers": config.text_config.num_hidden_layers,
        "text_intermediate_size": config.text_config.intermediate_size,
        "text_layer_types": config.text_config.layer_types,
        "text_linear_modules": text_modules,
        "vision_linear_modules": vision_modules,
        "lm_head_modules": [module for module in modules if module["name"] == "lm_head"],
        "linear_modules": modules,
        "note": "Built from the pinned model config on meta tensors; no checkpoint weights loaded.",
    }


def inspect_local_qwen35_defaults() -> dict:
    """Inventory the installed Transformers Qwen3.5 default config on meta.

    This is a package-source inspection, not a substitute for the exact
    checkpoint config: library defaults may describe another model size.
    No checkpoint weights or remote model files are downloaded.
    """
    try:
        from accelerate import init_empty_weights
        import torch
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
    except ImportError as exc:
        raise RuntimeError("install transformers, accelerate, and torch before local architecture inspection") from exc

    config = Qwen3_5Config()
    with init_empty_weights():
        model = Qwen3_5ForConditionalGeneration(config)
    modules = []
    for name, module in model.named_modules():
        if hasattr(module, "in_features") and hasattr(module, "out_features"):
            modules.append({
                "name": name,
                "in_features": int(module.in_features),
                "out_features": int(module.out_features),
                "class": type(module).__name__,
            })

    text_prefix = "model.language_model."
    vision_prefix = "model.visual."
    text_modules = [module for module in modules if module["name"].startswith(text_prefix)]
    vision_modules = [module for module in modules if module["name"].startswith(vision_prefix)]
    return {
        "model_id": None,
        "config_source": "installed_transformers_default",
        "model_revision": None,
        "checkpoint_config_exact": False,
        "transformers_version": importlib.metadata.version("transformers"),
        "accelerate_version": importlib.metadata.version("accelerate"),
        "torch_version": torch.__version__,
        "model_type": config.model_type,
        "text_model_type": config.text_config.model_type,
        "text_hidden_size": config.text_config.hidden_size,
        "text_num_hidden_layers": config.text_config.num_hidden_layers,
        "text_intermediate_size": config.text_config.intermediate_size,
        "text_layer_types": config.text_config.layer_types,
        "text_linear_modules": text_modules,
        "vision_linear_modules": vision_modules,
        "lm_head_modules": [module for module in modules if module["name"] == "lm_head"],
        "linear_modules": modules,
        "note": "Transformers package defaults only; not the Qwen3.5-2B checkpoint inventory.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_id", nargs="?", default="Qwen/Qwen3.5-2B")
    parser.add_argument(
        "--revision",
        help="full immutable 40-character lowercase repository commit SHA (required except with --local-default)",
    )
    parser.add_argument("--local-default", action="store_true", help="inspect installed Qwen3.5 default config without fetching a checkpoint")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.local_default and args.revision is not None:
        parser.error("--revision cannot be combined with --local-default")
    if not args.local_default and args.revision is None:
        parser.error("--revision is required for checkpoint inspection; use --local-default for package defaults")
    manifest = (
        inspect_local_qwen35_defaults()
        if args.local_default
        else inspect(args.model_id, revision=args.revision)
    )
    default_name = "qwen_architecture_manifest_default.json" if args.local_default else "qwen_architecture_manifest.json"
    path = args.output or Path("experiments/results") / default_name
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(manifest, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    print(json.dumps(manifest, indent=2))
