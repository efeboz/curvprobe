"""Hutchinson, Lanczos, and Golub--Meurant curvature estimators."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch
from torch import Tensor

from . import paramvec as pv
from .hvp import CurvatureOperator
from .paramvec import ParamVector

__all__ = [
    "BlockStats",
    "BlockQuadrature",
    "hutchinson_trace",
    "hutchinson_diag",
    "lanczos",
    "ritz_values",
    "quadrature_weights",
    "block_top_eigenvalues",
    "block_quadrature",
    "block_newton_gain",
    "newton_gains",
]

Blocks = dict[str, Sequence[str]]


@dataclass
class BlockStats:
    mean: dict[str, float]
    std: dict[str, float] = field(default_factory=dict)
    sem: dict[str, float] = field(default_factory=dict)
    n_probes: int = 0
    per_probe: dict[str, list[float]] = field(default_factory=dict)

    @staticmethod
    def from_samples(samples: dict[str, list[float]]) -> BlockStats:
        stats = BlockStats(mean={}, n_probes=len(next(iter(samples.values()))) if samples else 0)
        for name, vals in samples.items():
            t = torch.tensor(vals, dtype=torch.float64)
            n = t.numel()
            stats.mean[name] = t.mean().item()
            stats.std[name] = t.std(unbiased=True).item() if n > 1 else 0.0
            stats.sem[name] = stats.std[name] / (n**0.5) if n > 1 else 0.0
            stats.per_probe[name] = [float(x) for x in vals]
        return stats


def _probe(op: CurvatureOperator, generator: torch.Generator, distribution: str) -> ParamVector:
    template = op.params
    if distribution == "rademacher":
        return pv.rademacher_like(template, generator)
    if distribution == "gaussian":
        return pv.normal_like(template, generator)
    raise ValueError(f"unknown probe distribution {distribution!r}")


# Estimate tr(C_mm) for every block.
#
# isolate=False (default): one full-support probe serves every block, so the
# whole profile costs n_probes matvecs. Cross-block terms are zero-mean, so this
# stays unbiased but carries their variance.
# isolate=True: zero the probe outside each block in turn. No cross-block
# variance, at n_probes * len(blocks) matvecs.
#
# Tell for too few probes: with isolate=False a GGN block trace can come out
# negative even though G is PSD.
def hutchinson_trace(
    op: CurvatureOperator,
    blocks: Blocks,
    *,
    n_probes: int = 16,
    seed: int = 0,
    distribution: str = "rademacher",
    isolate: bool = False,
) -> BlockStats:
    g = torch.Generator(device=op.device).manual_seed(seed)
    samples: dict[str, list[float]] = {m: [] for m in blocks}

    for _ in range(n_probes):
        v = _probe(op, g, distribution)
        if isolate:
            for m, names in blocks.items():
                cv = op.block_matvec(v, names)
                q = torch.stack([(v[n] * cv[n]).sum() for n in names]).sum()
                samples[m].append(q.item())
        else:
            for m, q in op.quadratic_forms(v, blocks).items():
                samples[m].append(q.item())
    return BlockStats.from_samples(samples)


# Estimate `diag(C)` by the elementwise mean of `v * Cv`.
#
# Rademacher probes make this unbiased directly, since `v * v = 1`
# elementwise. Returns the diagonal estimate and, per block, the sum of its
# absolute values: a scale-free stand-in for the trace that survives an
# indefinite Hessian.
def hutchinson_diag(
    op: CurvatureOperator,
    blocks: Blocks,
    *,
    n_probes: int = 16,
    seed: int = 0,
) -> tuple[ParamVector, BlockStats]:
    g = torch.Generator(device=op.device).manual_seed(seed)
    acc = op.zeros()
    samples: dict[str, list[float]] = {m: [] for m in blocks}

    for i in range(n_probes):
        v = pv.rademacher_like(op.params, g)
        cv = op.matvec(v)
        contrib = pv.mul(v, cv)
        for k in acc:
            acc[k] = acc[k] + contrib[k]
        running = {k: t / (i + 1) for k, t in acc.items()}
        for m, names in blocks.items():
            samples[m].append(torch.stack([running[n].abs().sum() for n in names]).sum().item())
    diag = {k: t / n_probes for k, t in acc.items()}
    return diag, BlockStats.from_samples(samples)


# Symmetric Lanczos, returning `(alpha, beta, Q)` with `T = tridiag(beta, alpha, beta)`.
#
# Full reorthogonalisation against all stored vectors (twice per step, the
# Daniel-Gragg-Kaufman-Stewart rule of thumb) keeps the Ritz values usable at
# the ~1e-10 level in float64; without it, ghost eigenvalues appear after
# roughly a dozen steps.
#
# The iteration stops early on breakdown (`beta_j ~= 0`), which means the
# Krylov space is exhausted; the returned `T` is then exact on that
# invariant subspace.
def lanczos(
    matvec: Callable[[Tensor], Tensor],
    dim: int,
    k: int,
    *,
    v0: Tensor | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 0,
    reorth: bool = True,
    breakdown_tol: float = 1e-12,
) -> tuple[Tensor, Tensor, Tensor]:
    k = min(k, dim)
    Q = torch.zeros(k, dim, device=device, dtype=dtype)
    alpha = torch.zeros(k, device=device, dtype=dtype)
    beta = torch.zeros(max(k - 1, 0), device=device, dtype=dtype)

    if v0 is None:
        g = torch.Generator(device=device).manual_seed(seed)
        q = torch.randn(dim, generator=g, device=device, dtype=dtype)
    else:
        q = v0.to(device=device, dtype=dtype).clone()
    nrm = q.norm()
    if nrm <= breakdown_tol:
        raise ValueError("Lanczos start vector is numerically zero")
    q = q / nrm

    q_prev = torch.zeros_like(q)
    b_prev = torch.zeros((), device=device, dtype=dtype)
    used = k

    for j in range(k):
        Q[j] = q
        w = matvec(q).to(dtype)
        a = torch.dot(q, w)
        alpha[j] = a
        w = w - a * q - b_prev * q_prev
        if reorth:
            for _ in range(2):
                w = w - Q[: j + 1].T @ (Q[: j + 1] @ w)
        b = w.norm()
        if j + 1 < k:
            if b <= breakdown_tol * max(float(a.abs()), 1.0):
                used = j + 1
                break
            beta[j] = b
            q_prev, q, b_prev = q, w / b, b

    return alpha[:used], beta[: max(used - 1, 0)], Q[:used]


def _tridiagonal(alpha: Tensor, beta: Tensor) -> Tensor:
    T = torch.diag(alpha)
    if beta.numel():
        T = T + torch.diag(beta, 1) + torch.diag(beta, -1)
    return T


# Eigenvalues of `T_k`, ascending. Extremal ones converge first.
def ritz_values(alpha: Tensor, beta: Tensor) -> Tensor:
    return torch.linalg.eigvalsh(_tridiagonal(alpha.double(), beta.double()))


# Gauss quadrature nodes `theta_j` and weights `w_j = (e1^T q_j)^2` from `T_k`.
#
# Golub-Meurant: for any `f` and any unit start vector `u`,
# `u^T f(A) u ~= sum_j w_j f(theta_j)`, exact for polynomials of degree < 2k.
def quadrature_weights(alpha: Tensor, beta: Tensor) -> tuple[Tensor, Tensor]:
    theta, S = torch.linalg.eigh(_tridiagonal(alpha.double(), beta.double()))
    return theta, S[0] ** 2


# Top-`k` Ritz values of the block operator (descending).
def block_top_eigenvalues(
    op: CurvatureOperator,
    names: Sequence[str],
    *,
    k: int = 8,
    n_iter: int | None = None,
    seed: int = 0,
) -> list[float]:
    dim = op.block_dim(names)
    steps = n_iter if n_iter is not None else max(2 * k, k + 8)
    alpha, beta, _ = lanczos(
        op.block_operator(names),
        dim,
        steps,
        device=op.device,
        dtype=op.dtype or torch.float32,
        seed=seed,
    )
    vals = ritz_values(alpha, beta)
    return vals.flip(0)[:k].tolist()


# Everything `T_k` knows about `g^T f(C_mm) g`, for any `f`.
#
# Separating this from the gain is not just tidiness: the Gauss nodes and
# weights do not depend on the damping, so one Lanczos run per block serves
# every `lambda`. That is what makes a *globally* consistent damping affordable
# (see newton_gains).
@dataclass
class BlockQuadrature:
    block: str  # label of the block these nodes belong to
    nodes: Tensor  # Ritz values theta_j of the block operator
    weights: Tensor  # (e1^T q_j)^2, summing to 1
    grad_norm: float

    @property
    def theta_max(self) -> float:
        return float(self.nodes.max()) if self.nodes.numel() else 0.0

    # `g^T f(C_mm) g ~= ||g||^2 sum_j w_j f(theta_j)`, exact for deg(f) < 2k.
    def quadratic_form(self, f: Callable[[Tensor], Tensor]) -> float:
        if self.grad_norm == 0.0:
            return 0.0
        return float(self.grad_norm) ** 2 * float((self.weights * f(self.nodes)).sum())

    # `0.5 g^T (C_mm + lambda I)^-1 g`, the block Newton decrement.
    def newton_gain(self, lam: float) -> float:
        return 0.5 * self.quadratic_form(lambda t: 1.0 / (t.clamp_min(0.0) + lam))


# Lanczos on the block operator started at `g/||g||`: `k` matvecs.
#
# Golub-Meurant: with that start vector the tridiagonal `T_k` alone gives a
# Gauss quadrature rule for `g^T f(C_mm) g`, with no eigenvectors needed.
def block_quadrature(
    op: CurvatureOperator,
    names: Sequence[str],
    grad: ParamVector,
    *,
    k: int = 12,
    label: str | None = None,
) -> BlockQuadrature:
    names = list(names)
    label = label or names[0]
    g_flat = pv.flatten(grad, names)
    gnorm = float(g_flat.norm())
    if gnorm == 0.0:
        empty = torch.zeros(0, dtype=torch.float64)
        return BlockQuadrature(block=label, nodes=empty, weights=empty, grad_norm=0.0)

    alpha, beta, _ = lanczos(
        op.block_operator(names),
        g_flat.numel(),
        k,
        v0=g_flat,
        device=op.device,
        dtype=op.dtype or torch.float32,
    )
    nodes, weights = quadrature_weights(alpha, beta)
    return BlockQuadrature(block=label, nodes=nodes, weights=weights, grad_norm=gnorm)


# Block Newton gains for every block under one *shared* damping `lambda`.
#
# The gain is a predicted loss decrease, an absolute quantity in loss units,
# so it is only comparable across blocks if every block is damped identically.
# A per-block `lambda proportional to theta_max(m)` would silently turn the score into
# `||g_m||^2 / theta_max(m)`, a different (and unitless) ranking.
#
# `damping_rel` therefore scales the *global* largest Ritz value:
# `lambda = damping_rel * max_m theta_max(m)`. Pass `damping` to fix `lambda` outright.
#
# Use with the GGN: PSD makes `(G+lambdaI)^-1` well defined and the gain positive
# for every `lambda > 0`.
def newton_gains(
    op: CurvatureOperator,
    blocks: Blocks,
    grad: ParamVector,
    *,
    damping: float | None = None,
    damping_rel: float = 1e-2,
    k: int = 12,
) -> tuple[dict[str, float], dict[str, BlockQuadrature], float]:
    quads = {m: block_quadrature(op, names, grad, k=k, label=m) for m, names in blocks.items()}
    if damping is not None:
        lam = damping
    else:
        theta_max = max((q.theta_max for q in quads.values()), default=0.0)
        lam = max(damping_rel * theta_max, 1e-12)
    return {m: q.newton_gain(lam) for m, q in quads.items()}, quads, lam


# Single-block convenience wrapper around block_quadrature.
#
# Only meaningful for cross-block comparison when the same absolute `damping`
# is used everywhere; prefer newton_gains for that.
def block_newton_gain(
    op: CurvatureOperator,
    names: Sequence[str],
    grad: ParamVector,
    *,
    damping: float = 1e-3,
    k: int = 12,
) -> dict[str, float]:
    q = block_quadrature(op, names, grad, k=k)
    return {
        "gain": q.newton_gain(damping),
        "grad_norm": q.grad_norm,
        "lambda": damping,
        "theta_max": q.theta_max,
    }
