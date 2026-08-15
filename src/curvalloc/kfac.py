"""Kronecker-factored curvature (K-FAC) for linear modules.

For ``y = W a`` with output-gradient ``Ds = ∂L_sample/∂y``, the per-sample weight
gradient is the rank-one matrix ``Ds aᵀ``. K-FAC approximates the Fisher block by
``F ≈ A ⊗ B`` with ``A = E[a aᵀ]`` (``d_in × d_in``) and ``B = E[Ds Dsᵀ]``
(``d_out × d_out``) -- i.e. it assumes activations and output-gradients are
independent.

This is the only signal in the library that is *dimensionally matched to the rank
decision*: an eigenpair ``(λ_i, u_i)`` of ``A`` and ``(μ_j, v_j)`` of ``B`` give a
rank-one weight-space direction ``v_j u_iᵀ`` with marginal curvature ``λ_i μ_j``.
Sorting those products gives a marginal value per rank increment, which is
exactly what a rank knapsack needs. Block-Hessian eigenvectors, by contrast,
reshape to generically full-rank matrices and carry no such reading.

Scaling convention
------------------
Autograd hands back ``g = ∂L̄/∂y`` for the *mean* loss over ``M`` samples
(batch × token positions), so ``Ds = M g``. Accumulated over the probe set:
``A = (Σ_b Aᵇ_sum) / M_total`` and ``B = (Σ_b M_b² · Bᵇ_sum) / M_total``. With
this convention ``tr(A)·tr(B)`` estimates ``E‖∇_W L_sample‖²`` and is comparable
across modules of different width and sequence length.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from .hvp import ProbeTask, to_device

__all__ = ["KFACFactors", "collect_kfac"]


@dataclass
class KFACFactors:
    """Eigen-spectra of the two Kronecker factors of one linear module."""

    name: str
    a_eigs: Tensor  # descending, length d_in
    b_eigs: Tensor  # descending, length d_out
    n_samples: int

    @property
    def d_in(self) -> int:
        return int(self.a_eigs.numel())

    @property
    def d_out(self) -> int:
        return int(self.b_eigs.numel())

    def trace(self) -> float:
        """tr(A ⊗ B) = tr(A)·tr(B) -- the K-FAC estimate of tr(F_m)."""
        return float(self.a_eigs.sum() * self.b_eigs.sum())

    def spectrum(self, top: int | None = None) -> Tensor:
        """Products ``λ_i μ_j`` in descending order.

        The full outer product has ``d_in · d_out`` entries; ``top`` truncates it,
        which is all any rank knapsack ever reads (``top = r_max`` suffices).
        """
        n = min(top or self.d_in * self.d_out, self.d_in * self.d_out)
        # Both factors are sorted descending, so the n largest products live in
        # the leading n x n corner.
        m = min(n, self.d_in)
        k = min(n, self.d_out)
        prod = torch.outer(self.b_eigs[:k], self.a_eigs[:m]).reshape(-1)
        return torch.sort(prod, descending=True).values[:n]

    def rank_value(self, r: int) -> float:
        """Marginal value of the ``r``-th rank increment (1-indexed)."""
        s = self.spectrum(top=r)
        return float(s[r - 1]) if s.numel() >= r else 0.0

    def effective_rank(self, threshold: float = 0.99) -> int:
        """Smallest ``r`` whose top-``r`` Kronecker directions hold ``threshold``
        of the total spectral mass -- a scale-free "how much rank does this module
        actually use" readout."""
        s = self.spectrum()
        total = float(s.sum())
        if total <= 0:
            return 0
        c = torch.cumsum(s, 0) / total
        return int(torch.searchsorted(c, torch.tensor(threshold, dtype=c.dtype)).item()) + 1


class _LinearCollector:
    """Forward/backward hooks accumulating the two raw factor sums."""

    def __init__(self, module: nn.Linear, include_bias: bool):
        self.module = module
        self.include_bias = include_bias and module.bias is not None
        d_in = module.in_features + (1 if self.include_bias else 0)
        self.a_sum = torch.zeros(d_in, d_in, dtype=torch.float64)
        self.b_sum = torch.zeros(module.out_features, module.out_features, dtype=torch.float64)
        self.n_samples = 0
        self._handles: list[Any] = []

    def attach(self) -> None:
        self._handles.append(self.module.register_forward_hook(self._forward))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _forward(self, mod: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
        # Accumulate in float64 on CPU: MPS has no float64, and these outer-product
        # sums are the one place where accumulation error would bias the spectra.
        a = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).cpu().double()
        if self.include_bias:
            a = torch.cat([a, torch.ones(a.shape[0], 1, dtype=a.dtype)], dim=1)
        m = a.shape[0]
        self.a_sum += a.T @ a
        self.n_samples += m
        if output.requires_grad:
            output.register_hook(lambda g, m=m: self._backward(g, m))

    def _backward(self, grad_output: Tensor, m: int) -> None:
        g = grad_output.detach().reshape(-1, grad_output.shape[-1]).cpu().double()
        # Ds = m * g, hence the m^2 factor on the raw outer-product sum.
        self.b_sum += (m * m) * (g.T @ g)

    def factors(self) -> tuple[Tensor, Tensor]:
        if self.n_samples == 0:
            raise RuntimeError(f"no samples collected for {self.module}")
        return self.a_sum / self.n_samples, self.b_sum / self.n_samples


def collect_kfac(
    model: nn.Module,
    task: ProbeTask,
    batches: Sequence[Any],
    module_names: Sequence[str],
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
    include_bias: bool = False,
    ridge: float = 0.0,
) -> dict[str, KFACFactors]:
    """One forward/backward pass per batch collects factors for every named module.

    ``ridge`` adds ``ridge · mean(diag)`` to each factor before the eigen-solve;
    it only regularises the spectra (no inverse is taken here), so the default 0
    is fine unless a factor is exactly singular.
    """
    model = model.to(device=device, dtype=dtype) if dtype is not None else model.to(device)
    was_training = model.training
    model.eval()

    lookup = dict(model.named_modules())
    collectors: dict[str, _LinearCollector] = {}
    for name in module_names:
        mod = lookup.get(name)
        if not isinstance(mod, nn.Linear):
            raise TypeError(f"K-FAC target {name!r} is {type(mod).__name__}, expected nn.Linear")
        collectors[name] = _LinearCollector(mod, include_bias)

    for c in collectors.values():
        c.attach()
    try:
        for batch in batches:
            batch = to_device(batch, device, dtype)
            model.zero_grad(set_to_none=True)
            loss = task.loss(model, batch)
            loss.backward()
    finally:
        for c in collectors.values():
            c.detach()
        model.zero_grad(set_to_none=True)
        model.train(was_training)

    out: dict[str, KFACFactors] = {}
    for name, c in collectors.items():
        A, B = c.factors()
        if ridge > 0:
            A = A + ridge * float(A.diagonal().mean()) * torch.eye(A.shape[0], dtype=A.dtype)
            B = B + ridge * float(B.diagonal().mean()) * torch.eye(B.shape[0], dtype=B.dtype)
        # Both factors are PSD by construction; clamp the numerical negatives.
        a_eigs = torch.linalg.eigvalsh(A).clamp_min(0).flip(0)
        b_eigs = torch.linalg.eigvalsh(B).clamp_min(0).flip(0)
        out[name] = KFACFactors(name=name, a_eigs=a_eigs, b_eigs=b_eigs, n_samples=c.n_samples)
    return out
