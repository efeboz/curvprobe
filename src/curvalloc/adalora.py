"""A minimal AdaLoRA baseline (Zhang et al., 2023), budget-matched to our plans.

AdaLoRA is the natural competitor: it also spends a fixed rank budget unevenly,
but it decides *during* training by pruning an SVD-parameterised adapter, whereas
this repo decides *a priori* from curvature of the frozen model. Comparing them
is only fair if the final trainable-parameter count matches, which is what
:func:`target_rank_for_budget` enforces.

Reimplemented here rather than imported so that the budget accounting, the
schedule and the importance statistic are all visible and testable. Deviations
from the paper are listed in :func:`inject_adalora`.

    ΔW = P Λ Q,  P ∈ R^{d_out×r},  Λ = diag(λ),  Q ∈ R^{r×d_in}

with an orthogonality penalty on P and Q, and triplets pruned by a smoothed
sensitivity score under a cubic budget schedule.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

__all__ = [
    "AdaLoRALinear",
    "AdaLoRAConfig",
    "AdaLoRAController",
    "inject_adalora",
    "orthogonality_penalty",
    "target_rank_for_budget",
]


class AdaLoRALinear(nn.Module):
    """``y = W x + b + (alpha/r) · P Λ Q x`` with ``Λ`` diagonal and prunable."""

    def __init__(self, base: nn.Linear, r: int, alpha: float,
                 generator: torch.Generator | None = None):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r
        dtype, device = base.weight.dtype, base.weight.device

        def randn(*shape: int) -> Tensor:
            t = torch.empty(*shape, dtype=dtype, device=device)
            with torch.no_grad():
                t.normal_(0.0, 0.02, generator=generator)
            return t

        self.lora_P = nn.Parameter(randn(base.out_features, r))
        self.lora_Q = nn.Parameter(randn(r, base.in_features))
        # Λ = 0 at init makes the adapted model identical to the base model,
        # exactly as in LoRALinear, so all methods start from the same function.
        self.lora_E = nn.Parameter(torch.zeros(r, dtype=dtype, device=device))
        self.register_buffer("rank_mask", torch.ones(r, dtype=dtype, device=device))

    @property
    def active_rank(self) -> int:
        return int(self.rank_mask.sum().item())

    def forward(self, x: Tensor) -> Tensor:
        lam = self.lora_E * self.rank_mask
        h = torch.nn.functional.linear(x, self.lora_Q) * lam
        return self.base(x) + torch.nn.functional.linear(h, self.lora_P) * self.scaling

    def extra_repr(self) -> str:
        return f"r={self.r}, active={self.active_rank}, scaling={self.scaling:g}"


def orthogonality_penalty(model: nn.Module) -> Tensor:
    """``Σ ‖PᵀP − I‖² + ‖QQᵀ − I‖²`` over all AdaLoRA layers.

    Keeps ``P`` and ``Q`` near-orthonormal so that ``λ_i`` really is the singular
    value of the ``i``-th direction; without it, pruning by ``λ`` is meaningless.
    """
    total = None
    for mod in model.modules():
        if not isinstance(mod, AdaLoRALinear):
            continue
        eye = torch.eye(mod.r, dtype=mod.lora_P.dtype, device=mod.lora_P.device)
        term = (mod.lora_P.T @ mod.lora_P - eye).pow(2).sum() + (
            mod.lora_Q @ mod.lora_Q.T - eye
        ).pow(2).sum()
        total = term if total is None else total + term
    return total if total is not None else torch.zeros(())


def target_rank_for_budget(shapes: Sequence[tuple[int, int]], budget: int) -> int:
    """Largest uniform final rank whose adapter cost fits ``budget``.

    An AdaLoRA triplet costs ``d_in + d_out + 1`` parameters, so budget matching
    against LoRA (``d_in + d_out`` per rank) is off by one parameter per active
    triplet; the runner reports both counts rather than hiding the difference.
    """
    per_rank = sum(d_out + d_in + 1 for d_out, d_in in shapes)
    return max(budget // per_rank, 1) if per_rank else 1


@dataclass
class AdaLoRAConfig:
    """Schedule and smoothing constants; defaults follow the paper's GLUE setup."""

    total_steps: int
    target_total_rank: int          # b^(T): total active triplets at the end
    init_rank: int                  # r per module at initialisation
    warmup_steps: int = 0           # t_i: no pruning before this
    final_steps: int = 0            # t_f: budget fixed for the last t_f steps
    beta1: float = 0.85             # EMA of sensitivity
    beta2: float = 0.85             # EMA of sensitivity uncertainty
    mask_interval: int = 10
    orth_weight: float = 0.1


class AdaLoRAController:
    """Owns the importance statistics and applies the rank mask during training.

    Call :meth:`update` after ``loss.backward()`` and before ``optimizer.step()``:
    the sensitivity ``|w · ∇w|`` needs the gradients of the current step.
    """

    def __init__(self, model: nn.Module, cfg: AdaLoRAConfig):
        self.cfg = cfg
        self.layers: dict[str, AdaLoRALinear] = {
            n: m for n, m in model.named_modules() if isinstance(m, AdaLoRALinear)
        }
        if not self.layers:
            raise ValueError("no AdaLoRA layers found")
        self.initial_budget = sum(m.r for m in self.layers.values())
        self._ema_sensitivity: dict[str, Tensor] = {
            n: torch.zeros(m.r) for n, m in self.layers.items()
        }
        self._ema_uncertainty: dict[str, Tensor] = {
            n: torch.zeros(m.r) for n, m in self.layers.items()
        }

    def budget_at(self, step: int) -> int:
        cfg = self.cfg
        b0, bT = self.initial_budget, cfg.target_total_rank
        t_i, t_f, T = cfg.warmup_steps, cfg.final_steps, cfg.total_steps
        if step <= t_i:
            return b0
        if step >= T - t_f:
            return bT
        progress = 1.0 - (step - t_i) / max(T - t_f - t_i, 1)
        return int(round(bT + (b0 - bT) * progress**3))

    @torch.no_grad()
    def _triplet_scores(self) -> dict[str, Tensor]:
        """Smoothed sensitivity per triplet: ``s(λ_i) + mean_j s(P_ji) + mean_j s(Q_ij)``.

        Sensitivity ``I = |w · ∇w|`` is the first-order estimate of the loss
        change from zeroing ``w``; the EMA and its deviation term (``Ī · Ū``)
        de-noise it across minibatches, as in the paper.
        """
        b1, b2 = self.cfg.beta1, self.cfg.beta2
        scores = {}
        for name, mod in self.layers.items():
            parts = []
            for tensor, reduce_dim in (
                (mod.lora_E, None), (mod.lora_P, 0), (mod.lora_Q, 1)
            ):
                if tensor.grad is None:
                    parts.append(torch.zeros(mod.r))
                    continue
                sens = (tensor * tensor.grad).abs().detach()
                parts.append(sens if reduce_dim is None else sens.mean(dim=reduce_dim))
            raw = parts[0] + parts[1] + parts[2]
            ema = self._ema_sensitivity[name] = b1 * self._ema_sensitivity[name] + (1 - b1) * raw
            unc = self._ema_uncertainty[name] = (
                b2 * self._ema_uncertainty[name] + (1 - b2) * (raw - ema).abs()
            )
            scores[name] = ema * unc
        return scores

    @torch.no_grad()
    def update(self, step: int) -> int:
        """Refresh statistics and, on schedule, re-mask to the current budget."""
        scores = self._triplet_scores()
        if step % self.cfg.mask_interval or step <= self.cfg.warmup_steps:
            return sum(m.active_rank for m in self.layers.values())

        budget = self.budget_at(step)
        flat = torch.cat([scores[n] for n in sorted(self.layers)])
        keep = min(budget, flat.numel())
        threshold = torch.topk(flat, keep).values.min() if keep > 0 else math.inf
        for name in sorted(self.layers):
            mask = (scores[name] >= threshold).to(self.layers[name].rank_mask.dtype)
            self.layers[name].rank_mask.copy_(mask)
        return sum(m.active_rank for m in self.layers.values())

    def trainable_parameters(self) -> int:
        """Effective count: only unmasked triplets contribute to ``ΔW``."""
        return sum(
            m.active_rank * (m.base.in_features + m.base.out_features + 1)
            for m in self.layers.values()
        )


def inject_adalora(
    model: nn.Module,
    target_modules: Iterable[str],
    *,
    init_rank: int = 12,
    alpha_ratio: float = 2.0,
    seed: int = 0,
    freeze_base: bool = True,
) -> nn.Module:
    """Replace the named ``nn.Linear`` modules with :class:`AdaLoRALinear`.

    Deviations from the reference implementation, stated so the baseline can be
    judged: no separate learning rate for ``Λ``; the orthogonality penalty is
    added by the caller (see :func:`orthogonality_penalty`) rather than fused
    into the module; and pruning uses a hard mask rather than a soft decay.
    None of these change the budget accounting, which is what the comparison
    matches on.
    """
    from .lora import _get_module, _set_module

    if freeze_base:
        for p in model.parameters():
            p.requires_grad_(False)
    generator = torch.Generator().manual_seed(seed)
    for name in sorted(target_modules):
        target = _get_module(model, name)
        if not isinstance(target, nn.Linear):
            raise TypeError(f"AdaLoRA target {name!r} is {type(target).__name__}")
        _set_module(model, name, AdaLoRALinear(target, init_rank, alpha_ratio * init_rank,
                                               generator))
    return model
