"""Summarize per-rank LoRA parameter costs from a Qwen module inventory."""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from collections import Counter
from pathlib import Path


FIELDS = (
    "model_type",
    "text_model_type",
    "transformers_version",
    "checkpoint_config_exact",
    "projection_family",
    "projection_name",
    "module_count",
    "in_features",
    "out_features",
    "parameters_per_rank_per_module",
    "parameters_per_rank_total",
)


def summarize(input_path: Path) -> list[dict[str, object]]:
    """Return deterministic projection counts and rank-linear parameter costs."""
    try:
        inventory = json.loads(input_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read architecture inventory: {exc}") from exc
    if not isinstance(inventory, dict):
        raise ValueError("architecture inventory must be a JSON object")
    modules = inventory.get("text_linear_modules")
    if not isinstance(modules, list) or not modules:
        raise ValueError("inventory must contain a non-empty text_linear_modules list")
    for key in ("model_type", "text_model_type", "transformers_version"):
        if not isinstance(inventory.get(key), str) or not inventory[key]:
            raise ValueError(f"inventory field {key} must be a non-empty string")
    exact = inventory.get("checkpoint_config_exact")
    if not isinstance(exact, bool):
        raise ValueError("checkpoint_config_exact must be a boolean")

    groups: Counter[tuple[str, str, int, int]] = Counter()
    family_modules: Counter[str] = Counter()
    family_costs: Counter[str] = Counter()
    seen_names: set[str] = set()
    for index, module in enumerate(modules):
        if not isinstance(module, dict):
            raise ValueError(f"text module {index} must be an object")
        name = module.get("name")
        in_features = module.get("in_features")
        out_features = module.get("out_features")
        if not isinstance(name, str) or not name:
            raise ValueError(f"text module {index} has an invalid name")
        if name in seen_names:
            raise ValueError(f"duplicate text module name: {name}")
        seen_names.add(name)
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in (in_features, out_features)
        ):
            raise ValueError(f"text module {name} has invalid feature dimensions")
        if ".linear_attn." in name:
            family = "linear_attention"
        elif ".self_attn." in name:
            family = "full_attention"
        elif ".mlp." in name:
            family = "mlp"
        else:
            family = "other_text_linear"
        projection_name = name.rsplit(".", 1)[-1]
        groups[(family, projection_name, in_features, out_features)] += 1

    rows: list[dict[str, object]] = []
    total_modules = 0
    total_per_rank = 0
    for (family, projection_name, in_features, out_features), count in sorted(groups.items()):
        per_module = in_features + out_features
        per_rank = count * per_module
        rows.append({
            "model_type": inventory["model_type"],
            "text_model_type": inventory["text_model_type"],
            "transformers_version": inventory["transformers_version"],
            "checkpoint_config_exact": exact,
            "projection_family": family,
            "projection_name": projection_name,
            "module_count": count,
            "in_features": in_features,
            "out_features": out_features,
            "parameters_per_rank_per_module": per_module,
            "parameters_per_rank_total": per_rank,
        })
        total_modules += count
        total_per_rank += per_rank
        family_modules[family] += count
        family_costs[family] += per_rank
    for family in sorted(family_modules):
        rows.append({
            "model_type": inventory["model_type"],
            "text_model_type": inventory["text_model_type"],
            "transformers_version": inventory["transformers_version"],
            "checkpoint_config_exact": exact,
            "projection_family": family,
            "projection_name": "TOTAL_FAMILY",
            "module_count": family_modules[family],
            "in_features": "",
            "out_features": "",
            "parameters_per_rank_per_module": "",
            "parameters_per_rank_total": family_costs[family],
        })
    rows.append({
        "model_type": inventory["model_type"],
        "text_model_type": inventory["text_model_type"],
        "transformers_version": inventory["transformers_version"],
        "checkpoint_config_exact": exact,
        "projection_family": "all_text",
        "projection_name": "TOTAL_TEXT_LINEAR_POOL",
        "module_count": total_modules,
        "in_features": "",
        "out_features": "",
        "parameters_per_rank_per_module": "",
        "parameters_per_rank_total": total_per_rank,
    })
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=Path("experiments/results/qwen_architecture_manifest_default.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("research/qwen_architecture_parameter_cost_default.csv"),
    )
    args = parser.parse_args()
    rows = summarize(args.input)
    write_csv(args.output, rows)
    print(f"wrote {len(rows)} projection-cost rows to {args.output}")


if __name__ == "__main__":
    main()
