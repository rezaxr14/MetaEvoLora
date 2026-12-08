"""Named fixed baselines used by the ablation matrix."""

from __future__ import annotations

from src.genetic.lora import Adapter, crossover, mutate

MUTATION_OPERATORS = {
    "gaussian": "factor-space Gaussian perturbation",
    "layer_selective": "Gaussian perturbation on a sampled module subset",
    "component_masking": "random effective-weight SVD component masking",
    "svd_singular_value": "multiplicative singular-value mutation",
    "subspace_rotation": "random orthogonal rotation of the retained left singular subspace",
    "adaptive_magnitude": "norm-scaled Gaussian perturbation",
}

CROSSOVER_OPERATORS = {
    "factor_interpolation": "direct A/B interpolation",
    "module_selective": "whole-module parent selection",
    "effective_interpolation": "rank-truncated effective-weight interpolation",
    "svd_subspace": "rank-component inheritance from parent effective-update SVDs",
    "dare_merge": "independent factor masks",
    "extrapolative": "parent-difference extrapolation",
}


def apply_mutation(parent: Adapter, name: str, *, seed: int, sigma: float = 0.01, fraction: float = 0.33) -> Adapter:
    if name not in MUTATION_OPERATORS:
        raise KeyError(f"unknown fixed mutation: {name}")
    return mutate(parent, name, seed=seed, sigma=sigma, fraction=fraction)


def apply_crossover(left: Adapter, right: Adapter, name: str, *, seed: int, mix: float = 0.5) -> Adapter:
    if name not in CROSSOVER_OPERATORS:
        raise KeyError(f"unknown fixed crossover: {name}")
    return crossover(left, right, name, seed=seed, mix=mix)
