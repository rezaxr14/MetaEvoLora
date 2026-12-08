"""Resumable CPU pilot runner with explicit experiment events."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from numbers import Integral
from pathlib import Path

import numpy as np

from ..genetic.lora import Adapter, AdapterArchive, AdapterSpec, crossover, mutate, random_adapter, validate_adapter


def _encode_adapter(adapter: Adapter) -> dict:
    return {
        "seed": adapter.seed,
        "metadata": adapter.metadata,
        "factors": {name: {"a": a.tolist(), "b": b.tolist()} for name, (a, b) in adapter.factors.items()},
    }


def _decode_adapter(payload: dict, spec: AdapterSpec, shapes: dict[str, tuple[int, int]]) -> Adapter:
    serialized = payload.get("factors")
    if not isinstance(serialized, dict) or set(serialized) != set(shapes):
        raise ValueError("checkpoint adapter module keys do not match the run configuration")
    factors = {}
    for name, (out_dim, in_dim) in shapes.items():
        values = serialized[name]
        if not isinstance(values, dict) or "a" not in values or "b" not in values:
            raise ValueError(f"checkpoint has invalid factor data for {name}")
        a = np.asarray(values["a"], dtype=np.float32)
        b = np.asarray(values["b"], dtype=np.float32)
        if a.shape != (spec.rank, in_dim) or b.shape != (out_dim, spec.rank):
            raise ValueError(f"checkpoint factor dimensions do not match the run configuration for {name}")
        factors[name] = (a, b)
    adapter = Adapter(factors, spec, int(payload["seed"]), dict(payload.get("metadata", {})))
    validate_adapter(adapter)
    return adapter


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def run(generations: int, population_size: int, seed: int, output: Path) -> dict:
    if isinstance(generations, bool) or not isinstance(generations, Integral) or generations < 1:
        raise ValueError("generations must be a positive integer")
    if isinstance(population_size, bool) or not isinstance(population_size, Integral) or population_size < 2:
        raise ValueError("population_size must be an integer of at least two")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    generations = int(generations)
    population_size = int(population_size)
    seed = int(seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = output.with_suffix(".checkpoint.json")
    spec = AdapterSpec(rank=4, alpha=8)
    shapes = {"layers.0.attn.q_proj": (8, 8), "layers.0.ffn.up_proj": (16, 8)}
    config = {
        "population_size": population_size,
        "seed": seed,
        "adapter_spec": {"rank": spec.rank, "alpha": spec.alpha, "dropout": spec.dropout},
        "module_shapes": {name: list(shape) for name, shape in shapes.items()},
    }
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state.get("format_version") is None:
            legacy_output = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
            legacy_config = legacy_output.get("config", {})
            legacy_seed = state.get("rng_seed", legacy_config.get("seed"))
            legacy_population_size = len(state.get("population", []))
            if legacy_seed != seed or legacy_population_size != population_size:
                raise ValueError("legacy checkpoint seed/population do not match this run")
            state["format_version"] = 1
            state["config"] = config
            state["archive_records"] = legacy_output.get("archive_records", [])
            state["rng_state"] = None
            state.setdefault("events", [])
            state.setdefault("scores", [])
            state["events"].append({
                "generation": state.get("generation", 0),
                "event": "legacy_checkpoint_migration",
                "rng_policy": "seeded continuation from checkpoint generation",
            })
            _write_json_atomic(checkpoint, state)
        if state.get("format_version") != 1:
            raise ValueError("unsupported checkpoint format version")
        if state.get("config") != config:
            raise ValueError("checkpoint configuration does not match this run")
        generation = state.get("generation", 0)
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
            raise ValueError("checkpoint generation must be a non-negative integer")
        if generation > generations:
            raise ValueError("requested generations precede the checkpoint state")
        for field in ("events", "scores", "archive_records"):
            if not isinstance(state.get(field, []), list):
                raise ValueError(f"checkpoint field {field} must be a list")
        if generation > 0 and not state.get("population"):
            raise ValueError("checkpoint is missing its saved population")
    else:
        state = {
            "format_version": 1,
            "config": config,
            "generation": 0,
            "events": [],
            "scores": [],
            "archive_records": [],
        }
    continuation_seed = seed + int(state.get("generation", 0)) * 1_000_003
    rng = np.random.default_rng(continuation_seed)
    if state.get("rng_state") is not None:
        rng.bit_generator.state = state["rng_state"]
    if state.get("population"):
        if not isinstance(state["population"], list) or len(state["population"]) != population_size:
            raise ValueError("checkpoint population size does not match this run")
        parents = [_decode_adapter(item, spec, shapes) for item in state["population"]]
    else:
        parents = [random_adapter(shapes, spec, seed + index) for index in range(population_size)]
    archive = AdapterArchive(records=list(state.get("archive_records", [])))
    for generation in range(state["generation"], generations):
        scored = []
        for adapter in parents:
            score = float(np.mean([np.linalg.norm(adapter.effective(name)) for name in adapter.factors]))
            fitness = {"synthetic_score": score, "stability": float(1.0 / (1.0 + score))}
            archive.add(adapter, fitness, generation)
            scored.append((score, adapter))
        scored.sort(key=lambda item: item[0], reverse=True)
        survivors = [adapter for _, adapter in scored[: max(1, population_size // 2)]]
        offspring = []
        while len(survivors) + len(offspring) < population_size:
            left = survivors[int(rng.integers(len(survivors)))]
            if rng.random() < 0.5:
                child = mutate(left, "adaptive_magnitude", sigma=0.01, seed=seed + generation * 1000 + len(offspring))
                operator = "adaptive_magnitude"
            else:
                right = survivors[int(rng.integers(len(survivors)))]
                child = crossover(left, right, "effective_interpolation", seed=seed + generation * 1000 + len(offspring))
                operator = "effective_interpolation"
            offspring.append(child)
        parents = survivors + offspring
        state["events"].append({"generation": generation, "survivor_seeds": [a.seed for a in survivors], "operators": [a.metadata.get("operator") for a in offspring], "best_score": scored[0][0]})
        state["generation"] = generation + 1
        state["scores"].append(scored[0][0])
        state["population"] = [_encode_adapter(adapter) for adapter in parents]
        state["archive_records"] = archive.records
        state["rng_state"] = rng.bit_generator.state
        _write_json_atomic(checkpoint, state)
    _write_json_atomic(output, {"config": {**config, "generations": generations}, "events": state["events"], "scores": state["scores"], "archive_records": archive.records})
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--population-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("experiments/results/resumable_pilot.json"))
    args = parser.parse_args()
    print(json.dumps(run(args.generations, args.population_size, args.seed, args.output), indent=2))
