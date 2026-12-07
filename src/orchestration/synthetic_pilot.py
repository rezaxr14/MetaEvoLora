from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..genetic.lora import AdapterArchive, AdapterSpec, crossover, mutate, random_adapter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    spec = AdapterSpec(rank=4, alpha=8)
    shapes = {"layers.0.attn.q_proj": (8, 8), "layers.0.ffn.up_proj": (16, 8)}
    parent = random_adapter(shapes, spec, args.seed)
    mutant = mutate(parent, "svd_singular_value", seed=args.seed + 1)
    child = crossover(parent, mutant, "effective_interpolation", seed=args.seed + 2)
    archive = AdapterArchive()
    archive.add(parent, {"synthetic_score": 0.50}, 0)
    archive.add(mutant, {"synthetic_score": 0.55}, 1)
    archive.add(child, {"synthetic_score": 0.57}, 2)
    output = Path(__file__).resolve().parents[3] / "experiments" / "results"
    output.mkdir(parents=True, exist_ok=True)
    (output / "synthetic_pilot.json").write_text(json.dumps(archive.records, indent=2))
    print(json.dumps({"best": archive.best("synthetic_score"), "path": str(output / "synthetic_pilot.json")}, indent=2))


if __name__ == "__main__":
    main()
