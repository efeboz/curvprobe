"""Minimal heterogeneous-rank LoRA injection with exact budget accounting."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator, Sequence

import torch
from torch import Tensor, nn

from .allocate import AllocationPlan

__all__ = [
    "LoRALinear",
    "inject_lora",
    "apply_unfrozen",
    "trainable_parameters",
    "count_trainable",
    "merge_lora",
]


class LoRALinear(nn.Module):
    def __init__(
        self, base: nn.Linear, r: int, alpha: float, generator: torch.Generator | None = None
    ):
        super().__init__()
        if r <= 0:
            raise ValueError("LoRALinear requires r >= 1")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r

        dtype, device = base.weight.dtype, base.weight.device
        a = torch.empty(r, base.in_features, dtype=dtype, device=device)
        # kaiming_uniform_(a=sqrt(5)), i.e. nn.Linear's own default, which reduces
        # to a uniform bound of 1/sqrt(fan_in).
        bound = 1.0 / math.sqrt(base.in_features)
        with torch.no_grad():
            a.uniform_(-bound, bound, generator=generator)
        self.lora_A = nn.Parameter(a)
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=dtype, device=device))

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    def forward(self, x: Tensor) -> Tensor:
        return (
            self.base(x)
            + torch.nn.functional.linear(torch.nn.functional.linear(x, self.lora_A), self.lora_B)
            * self.scaling
        )

    def delta_weight(self) -> Tensor:
        return self.scaling * (self.lora_B @ self.lora_A)

    def extra_repr(self) -> str:
        return f"r={self.r}, scaling={self.scaling:g}"


def _get_module(model: nn.Module, name: str) -> nn.Module:
    mod = model
    for part in name.split("."):
        mod = getattr(mod, part)
    return mod


def _set_module(model: nn.Module, name: str, new: nn.Module) -> None:
    parent_name, _, leaf = name.rpartition(".")
    parent = _get_module(model, parent_name) if parent_name else model
    setattr(parent, leaf, new)


# Replace every module with rank > 0 by a LoRALinear, in place.
#
# `freeze_base` freezes *all* pre-existing parameters first, so the trainable
# count after injection equals `plan.budget_used` exactly (asserted by
# `tests/test_lora.py`). Classification heads that must stay trainable should
# be unfrozen by the caller afterwards.
def inject_lora(
    model: nn.Module,
    plan: AllocationPlan,
    *,
    alpha_ratio: float = 2.0,
    seed: int = 0,
    freeze_base: bool = True,
    scaling_mode: str = "rank_stable",
) -> nn.Module:
    """Inject adapters in place using deterministic, nested initialization."""
    if scaling_mode not in ("constant", "rank_stable"):
        raise ValueError("scaling_mode must be 'constant' or 'rank_stable'")
    if freeze_base:
        for p in model.parameters():
            p.requires_grad_(False)

    for name, r in sorted(plan.ranks.items()):
        if r <= 0:
            continue
        target = _get_module(model, name)
        if not isinstance(target, nn.Linear):
            raise TypeError(f"LoRA target {name!r} is {type(target).__name__}, expected nn.Linear")
        # A generator per module makes adapter initialisation comparable across
        # allocation rules.  For the same training seed, rank-2 and rank-8
        # versions of a module share their first two A rows; adding/removing a
        # different module cannot shift every subsequent random draw.
        digest = hashlib.sha256(f"{seed}:{name}".encode()).digest()
        module_seed = int.from_bytes(digest[:8], "little") % (2**63 - 1)
        generator = torch.Generator().manual_seed(module_seed)
        alpha = alpha_ratio * r if scaling_mode == "constant" else alpha_ratio * math.sqrt(r)
        _set_module(model, name, LoRALinear(target, r, alpha, generator))
    return model


# `layerselect` consumer: freeze everything, then unfreeze the chosen modules.
def apply_unfrozen(model: nn.Module, plan: AllocationPlan) -> nn.Module:
    for p in model.parameters():
        p.requires_grad_(False)
    for name in plan.unfrozen:
        for p in _get_module(model, name).parameters():
            p.requires_grad_(True)
    return model


def trainable_parameters(model: nn.Module) -> Iterator[Tensor]:
    return (p for p in model.parameters() if p.requires_grad)


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in trainable_parameters(model))


# Fold `dW` back into the base weights and restore plain `nn.Linear`s.
#
# Used to evaluate an adapted model at zero adapter overhead, and to check that
# the adapted forward pass equals the merged one.
def merge_lora(model: nn.Module, names: Sequence[str] | None = None) -> nn.Module:
    targets = [
        n
        for n, m in model.named_modules()
        if isinstance(m, LoRALinear) and (names is None or n in set(names))
    ]
    for name in targets:
        lora: LoRALinear = _get_module(model, name)  # type: ignore[assignment]
        with torch.no_grad():
            lora.base.weight.add_(lora.delta_weight())
        _set_module(model, name, lora.base)
    return model
