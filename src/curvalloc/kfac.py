"""K-FAC factors and exact rank-constrained gains for local K-FAC quadratics."""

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
    name: str
    a_eigs: Tensor  # descending, length d_in
    b_eigs: Tensor  # descending, length d_out
    a_vecs: Tensor  # matching eigenvectors in columns
    b_vecs: Tensor  # matching eigenvectors in columns
    n_samples: int

    @property
    def d_in(self) -> int:
        return int(self.a_eigs.numel())

    @property
    def d_out(self) -> int:
        return int(self.b_eigs.numel())

    def trace(self) -> float:
        return float(self.a_eigs.sum() * self.b_eigs.sum())

    def spectrum(self, top: int | None = None) -> Tensor:
        """Return descending eigenvalues of the Kronecker product."""
        n = min(top or self.d_in * self.d_out, self.d_in * self.d_out)
        # Both factors are sorted descending, so the n largest products live in
        # the leading n x n corner.
        m = min(n, self.d_in)
        k = min(n, self.d_out)
        prod = torch.outer(self.b_eigs[:k], self.a_eigs[:m]).reshape(-1)
        return torch.sort(prod, descending=True).values[:n]

    def rank_value(self, r: int) -> float:
        s = self.spectrum(top=r)
        return float(s[r - 1]) if s.numel() >= r else 0.0

    def effective_rank(self, threshold: float = 0.99) -> int:
        """Return the smallest rank containing ``threshold`` of spectral mass."""
        s = self.spectrum()
        total = float(s.sum())
        if total <= 0:
            return 0
        c = torch.cumsum(s, 0) / total
        return int(torch.searchsorted(c, torch.tensor(threshold, dtype=c.dtype)).item()) + 1

    def rank_gain_spectrum(
        self,
        gradient: Tensor,
        *,
        top: int | None = None,
        damping_rel: float = 1e-2,
    ) -> Tensor:
        """Return marginal gains ``0.5 * sigma_i(B^-1/2 G A^-1/2)^2``."""
        if gradient.shape != (self.d_out, self.d_in):
            raise ValueError(
                f"gradient shape {tuple(gradient.shape)} does not match ({self.d_out}, {self.d_in})"
            )
        if damping_rel < 0:
            raise ValueError("damping_rel must be non-negative")

        grad = gradient.detach().to(device="cpu", dtype=torch.float64)
        eps = torch.finfo(torch.float64).eps
        a_scale = max(float(self.a_eigs.max()), eps)
        b_scale = max(float(self.b_eigs.max()), eps)
        a_inv_sqrt = (self.a_eigs + damping_rel * a_scale).clamp_min(eps).rsqrt()
        b_inv_sqrt = (self.b_eigs + damping_rel * b_scale).clamp_min(eps).rsqrt()

        coordinates = self.b_vecs.T @ grad @ self.a_vecs
        whitened = b_inv_sqrt[:, None] * coordinates * a_inv_sqrt[None, :]
        gains = 0.5 * torch.linalg.svdvals(whitened).square()
        n = min(top or gains.numel(), gains.numel())
        return gains[:n]


class _FactorCollector:
    """Accumulate K-FAC factors for a linear or one-hot embedding map."""

    def __init__(self, module: nn.Module, include_bias: bool):
        self.module = module
        self.is_embedding = isinstance(module, nn.Embedding)
        self.include_bias = include_bias and not self.is_embedding and module.bias is not None
        rows, cols = module.weight.shape
        cols += 1 if self.include_bias else 0
        self.a_sum = torch.zeros(cols, cols, dtype=torch.float64)
        self.b_sum = torch.zeros(rows, rows, dtype=torch.float64)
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
        raw = inputs[0].detach().cpu()
        if self.is_embedding:
            ids = raw.reshape(-1)
            m = ids.numel()
            # E[a a^T] for one-hot a is diag(token frequency).
            self.b_sum += torch.diag(torch.bincount(ids, minlength=self.b_sum.shape[0]).double())
        else:
            a = raw.reshape(-1, raw.shape[-1]).double()
            if self.include_bias:
                a = torch.cat([a, torch.ones(a.shape[0], 1, dtype=a.dtype)], dim=1)
            m = a.shape[0]
            self.a_sum += a.T @ a

        self.n_samples += m
        if output.requires_grad:
            output.register_hook(lambda g, m=m: self._backward(g, m))

    def _backward(self, grad_output: Tensor, m: int) -> None:
        g = grad_output.detach().reshape(-1, grad_output.shape[-1]).cpu().double()
        # Autograd hands back the mean-loss gradient, so Ds = m * g.
        outer = (m * m) * (g.T @ g)
        if self.is_embedding:
            self.a_sum += outer
        else:
            self.b_sum += outer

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
    """Collect K-FAC eigensystems for all named modules in one data pass."""
    model = model.to(device=device, dtype=dtype) if dtype is not None else model.to(device)
    was_training = model.training
    model.eval()

    lookup = dict(model.named_modules())
    collectors: dict[str, _FactorCollector] = {}
    for name in module_names:
        mod = lookup.get(name)
        if not isinstance(mod, (nn.Linear, nn.Embedding)):
            raise TypeError(
                f"K-FAC target {name!r} is {type(mod).__name__}, expected nn.Linear or nn.Embedding"
            )
        collectors[name] = _FactorCollector(mod, include_bias)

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
        a_eigs, a_vecs = torch.linalg.eigh(A)
        b_eigs, b_vecs = torch.linalg.eigh(B)
        a_eigs = a_eigs.clamp_min(0).flip(0)
        b_eigs = b_eigs.clamp_min(0).flip(0)
        a_vecs = a_vecs.flip(1)
        b_vecs = b_vecs.flip(1)
        out[name] = KFACFactors(
            name=name,
            a_eigs=a_eigs,
            b_eigs=b_eigs,
            a_vecs=a_vecs,
            b_vecs=b_vecs,
            n_samples=c.n_samples,
        )
    return out
