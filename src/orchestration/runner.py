"""Resumable CPU pilot runner with explicit experiment events."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..genetic.lora import Adapter, AdapterArchive, AdapterSpec, crossover, mutate, random_adapter


def _encode_adapter(adapter: Adapter) -> dict:
    return {
        "seed": adapter.seed,
        "metadata": adapter.metadata,
        "factors": {name: {"a": a.tolist(), "b": b.tolist()} for name, (a, b) in adapter.factors.items()},
    }


def _decode_adapter(payload: dict, spec: AdapterSpec) -> Adapter:
    factors = {name: (np.asarray(values["a"], dtype=np.float32), np.asarray(values["b"], dtype=np.float32)) for name, values in payload["factors"].items()}
    return Adapter(factors, spec, int(payload["seed"]), dict(payload.get("metadata", {})))


def run(generations: int, population_size: int, seed: int, output: Path) -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = output.with_suffix(".checkpoint.json")
    state = json.loads(checkpoint.read_text()) if checkpoint.exists() else {"generation": 0, "events": [], "scores": []}
    rng = np.random.default_rng(seed)
    spec = AdapterSpec(rank=4, alpha=8)
    shapes = {"layers.0.attn.q_proj": (8, 8), "layers.0.ffn.up_proj": (16, 8)}
    if state.get("population"):
        parents = [_decode_adapter(item, spec) for item in state["population"]]
        rng = np.random.default_rng(int(state.get("rng_seed", seed)))
    else:
        parents = [random_adapter(shapes, spec, seed + index) for index in range(population_size)]
    archive = AdapterArchive()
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
        state["rng_seed"] = seed
        checkpoint.write_text(json.dumps(state, indent=2))
    output.write_text(json.dumps({"config": {"generations": generations, "population_size": population_size, "seed": seed}, "events": state["events"], "scores": state["scores"], "archive_records": archive.records}, indent=2))
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--population-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("experiments/results/resumable_pilot.json"))
    args = parser.parse_args()
    print(json.dumps(run(args.generations, args.population_size, args.seed, args.output), indent=2))
