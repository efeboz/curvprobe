"""Pure vector algebra for parameter dictionaries used by ``torch.func``."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch
from torch import Tensor

ParamVector = dict[str, Tensor]

__all__ = [
    "ParamVector",
    "zeros_like",
    "add",
    "sub",
    "scale",
    "axpy",
    "dot",
    "norm",
    "mul",
    "clone",
    "rademacher_like",
    "normal_like",
    "restrict",
    "numel",
    "flatten",
    "unflatten",
    "flat_size",
]


def zeros_like(v: ParamVector) -> ParamVector:
    return {k: torch.zeros_like(t) for k, t in v.items()}


def clone(v: ParamVector) -> ParamVector:
    return {k: t.detach().clone() for k, t in v.items()}


def add(a: ParamVector, b: ParamVector) -> ParamVector:
    return {k: a[k] + b[k] for k in a}


def sub(a: ParamVector, b: ParamVector) -> ParamVector:
    return {k: a[k] - b[k] for k in a}


def scale(a: ParamVector, c: float) -> ParamVector:
    return {k: t * c for k, t in a.items()}


# alpha * x + y.
def axpy(alpha: float, x: ParamVector, y: ParamVector) -> ParamVector:
    return {k: y[k] + alpha * x[k] for k in x}


# Elementwise (Hadamard) product.
def mul(a: ParamVector, b: ParamVector) -> ParamVector:
    return {k: a[k] * b[k] for k in a}


# Euclidean inner product, accumulated in the common dtype as a 0-dim tensor.
def dot(a: ParamVector, b: ParamVector) -> Tensor:
    keys = list(a)
    if not keys:
        raise ValueError("empty ParamVector has no inner product")
    total = torch.zeros((), dtype=a[keys[0]].dtype, device=a[keys[0]].device)
    for k in keys:
        total = total + (a[k] * b[k]).sum()
    return total


def norm(a: ParamVector) -> Tensor:
    return dot(a, a).clamp_min(0).sqrt()


# Symmetric +/-1 probe. Minimum-variance choice among unit-variance Hutchinson probes.
def rademacher_like(v: ParamVector, generator: torch.Generator | None = None) -> ParamVector:
    out = {}
    for k, t in v.items():
        bits = torch.randint(0, 2, t.shape, generator=generator, device=t.device, dtype=torch.int8)
        out[k] = bits.to(t.dtype) * 2 - 1
    return out


def normal_like(v: ParamVector, generator: torch.Generator | None = None) -> ParamVector:
    return {
        k: torch.randn(t.shape, generator=generator, device=t.device, dtype=t.dtype)
        for k, t in v.items()
    }


# Project onto the coordinate subspace spanned by `names`.
#
# `keep_keys` retains the full key set with zeros elsewhere (so the result is
# a valid tangent for the full parameter space); otherwise only `names` are
# returned.
def restrict(v: ParamVector, names: Iterable[str], *, keep_keys: bool = True) -> ParamVector:
    names = set(names)
    if keep_keys:
        return {k: (t if k in names else torch.zeros_like(t)) for k, t in v.items()}
    return {k: v[k] for k in v if k in names}


def numel(v: ParamVector) -> int:
    return sum(t.numel() for t in v.values())


def flat_size(shapes: Sequence[tuple[int, ...]]) -> int:
    out = 0
    for s in shapes:
        n = 1
        for d in s:
            n *= d
        out += n
    return out


# Concatenate `names` (in the given order) into a single 1-D tensor.
def flatten(v: ParamVector, names: Sequence[str]) -> Tensor:
    return torch.cat([v[k].reshape(-1) for k in names])


# Inverse of flatten; keys outside `names` are filled with zeros.
def unflatten(flat: Tensor, template: ParamVector, names: Sequence[str]) -> ParamVector:
    out = {k: torch.zeros_like(t) for k, t in template.items()}
    off = 0
    for k in names:
        n = template[k].numel()
        out[k] = flat[off : off + n].reshape(template[k].shape).to(template[k].dtype)
        off += n
    if off != flat.numel():
        raise ValueError(f"flat vector has {flat.numel()} entries, expected {off}")
    return out
