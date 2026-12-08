"""Optional PyTorch bridge for the NumPy LoRA evolutionary representation.

This module is deliberately separate from :mod:`src.genetic.lora`, so the
synthetic evolutionary core does not require PyTorch. Factors retain the
repository convention ``A: (rank, in_features)`` and
``B: (out_features, rank)``; the model update is ``(alpha / rank) * B @ A``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .lora import Adapter, AdapterSpec, validate_adapter


class TorchLoRALinear(nn.Module):
    """Wrap a linear module with trainable LoRA factors and a frozen base.

    The wrapped module may be any ``nn.Module`` exposing a floating-point
    ``weight`` with shape ``(out_features, in_features)`` and returning a
    tensor from its forward pass. This supports ordinary linear projections
    while allowing compatible model-specific projection classes.
    """

    def __init__(
        self,
        base_layer: nn.Module,
        spec: AdapterSpec,
        a_factor: np.ndarray | Tensor,
        b_factor: np.ndarray | Tensor,
        *,
        freeze_base: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(base_layer, nn.Module):
            raise TypeError("base_layer must be a torch.nn.Module")
        if not isinstance(spec, AdapterSpec):
            raise TypeError("spec must be an AdapterSpec")
        if not isinstance(freeze_base, bool):
            raise TypeError("freeze_base must be a bool")
        weight = getattr(base_layer, "weight", None)
        if not isinstance(weight, Tensor) or weight.ndim != 2 or not torch.is_floating_point(weight):
            raise ValueError("base_layer must expose a floating-point matrix weight")
        if weight.device.type == "meta":
            raise ValueError("base_layer must have materialized weights before adapter injection")
        out_features, in_features = weight.shape
        if tuple(a_factor.shape) != (spec.rank, in_features):
            raise ValueError("A factor shape must be (rank, in_features)")
        if tuple(b_factor.shape) != (out_features, spec.rank):
            raise ValueError("B factor shape must be (out_features, rank)")

        a = torch.as_tensor(a_factor, device=weight.device, dtype=weight.dtype).detach().clone()
        b = torch.as_tensor(b_factor, device=weight.device, dtype=weight.dtype).detach().clone()
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError("LoRA factors must contain only finite values")

        self.base_layer = base_layer
        self.spec = spec
        self.lora_A = nn.Parameter(a)
        self.lora_B = nn.Parameter(b)
        self.dropout = nn.Dropout(float(spec.dropout))
        self.scaling = float(spec.alpha / spec.rank)
        self.training = base_layer.training
        self.dropout.train(base_layer.training)
        if freeze_base:
            for parameter in self.base_layer.parameters():
                parameter.requires_grad_(False)

    def forward(self, inputs: Tensor) -> Tensor:
        base_output = self.base_layer(inputs)
        low_rank = F.linear(F.linear(self.dropout(inputs), self.lora_A), self.lora_B)
        return base_output + low_rank * self.scaling


def _child(parent: nn.Module, name: str) -> nn.Module:
    if isinstance(parent, (nn.Sequential, nn.ModuleList)):
        return parent[int(name)]
    if isinstance(parent, nn.ModuleDict):
        return parent[name]
    return getattr(parent, name)


def _set_child(parent: nn.Module, name: str, child: nn.Module) -> None:
    if isinstance(parent, (nn.Sequential, nn.ModuleList)):
        parent[int(name)] = child
    elif isinstance(parent, nn.ModuleDict):
        parent[name] = child
    else:
        setattr(parent, name, child)


def _parent_and_leaf(root: nn.Module, qualified_name: str) -> tuple[nn.Module, str]:
    parts = qualified_name.split(".")
    if not qualified_name or any(not part for part in parts):
        raise ValueError("module names must be non-empty dotted paths")
    parent = root
    try:
        for part in parts[:-1]:
            parent = _child(parent, part)
    except (AttributeError, IndexError, KeyError, ValueError, TypeError) as exc:
        raise ValueError(f"module path does not exist: {qualified_name}") from exc
    return parent, parts[-1]


def inject_adapter(
    model: nn.Module,
    adapter: Adapter,
    *,
    freeze_base: bool = True,
) -> nn.Module:
    """Wrap each named adapter projection in ``model`` with TorchLoRALinear.

    All targets are resolved and dimension-checked before any module is
    replaced. The function mutates and returns ``model`` for convenient use
    in existing training code.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    validate_adapter(adapter)
    if not isinstance(freeze_base, bool):
        raise TypeError("freeze_base must be a bool")

    targets: list[tuple[str, nn.Module, str, nn.Module]] = []
    identities: set[int] = set()
    for name, (a_factor, b_factor) in adapter.factors.items():
        parent, leaf = _parent_and_leaf(model, name)
        try:
            base_layer = _child(parent, leaf)
        except (AttributeError, IndexError, KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"module path does not exist: {name}") from exc
        if isinstance(base_layer, TorchLoRALinear):
            raise ValueError(f"module is already LoRA-wrapped: {name}")
        if id(base_layer) in identities:
            raise ValueError("adapter target names may not alias the same module")
        identities.add(id(base_layer))
        weight = getattr(base_layer, "weight", None)
        if not isinstance(weight, Tensor) or weight.ndim != 2 or not torch.is_floating_point(weight):
            raise ValueError(f"target module must expose a floating-point matrix weight: {name}")
        if weight.device.type == "meta":
            raise ValueError(f"target module weights must be materialized before injection: {name}")
        if tuple(a_factor.shape) != (adapter.spec.rank, weight.shape[1]):
            raise ValueError(f"A factor dimensions do not match target module: {name}")
        if tuple(b_factor.shape) != (weight.shape[0], adapter.spec.rank):
            raise ValueError(f"B factor dimensions do not match target module: {name}")
        targets.append((name, parent, leaf, base_layer))

    replacements: list[tuple[nn.Module, str, TorchLoRALinear]] = []
    for name, parent, leaf, base_layer in targets:
        a_factor, b_factor = adapter.factors[name]
        wrapper = TorchLoRALinear(
            base_layer,
            adapter.spec,
            a_factor,
            b_factor,
            # Defer base-layer mutation until every candidate wrapper has
            # been constructed successfully, keeping failed injection atomic.
            freeze_base=False,
        )
        replacements.append((parent, leaf, wrapper))
    if freeze_base:
        for _, _, wrapper in replacements:
            for parameter in wrapper.base_layer.parameters():
                parameter.requires_grad_(False)
    for parent, leaf, wrapper in replacements:
        _set_child(parent, leaf, wrapper)
    return model


def export_adapter(
    model: nn.Module,
    *,
    seed: int,
    metadata: Mapping[str, Any] | None = None,
) -> Adapter:
    """Export all wrapped factors into the NumPy evolutionary format."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    wrapped = [(name, module) for name, module in model.named_modules() if isinstance(module, TorchLoRALinear)]
    if not wrapped:
        raise ValueError("model contains no TorchLoRALinear modules")
    spec = wrapped[0][1].spec
    if any(module.spec != spec for _, module in wrapped):
        raise ValueError("all wrapped modules must share one AdapterSpec")
    factors = {
        name: (
            module.lora_A.detach().to(device="cpu", dtype=torch.float32).numpy().copy(),
            module.lora_B.detach().to(device="cpu", dtype=torch.float32).numpy().copy(),
        )
        for name, module in wrapped
    }
    result = Adapter(factors=factors, spec=spec, seed=seed, metadata=dict(metadata or {}))
    validate_adapter(result)
    return result
