"""Reference implementations used to certify the matrix-free estimators.

Nothing here is meant to be fast: every routine is O(dim) or O(dim²) in curvature
products and exists only so that the cheap estimators can be checked against a
computation that shares as little machinery with them as possible.

The verification ladder (see ``tests/``), in increasing order of realism:

1. quadratic loss with a known Hessian -- exact to machine precision;
2. small MLP in float64 -- dense Hessian, Hutchinson trace, Lanczos spectrum;
3. central differences of gradients -- checks autograd against arithmetic;
4. complex step -- no subtractive cancellation, so it separates truncation error
   from round-off, but requires analytic ops (tanh yes, ReLU no);
5. cross-mode -- ``fwd_over_rev`` against ``double_backward`` on a real model.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from . import paramvec as pv
from .hvp import CurvatureOperator
from .paramvec import ParamVector

__all__ = [
    "rel_error",
    "dense_from_matvec",
    "dense_hessian_autograd",
    "central_difference_hvp",
    "richardson_hvp",
    "complex_step_grad",
    "VerificationResult",
    "verify_operator",
]


def rel_error(a: Tensor, b: Tensor, *, eps: float = 1e-300) -> float:
    """‖a-b‖ / max(‖b‖, eps) in float64."""
    a64, b64 = a.detach().double(), b.detach().double()
    return float((a64 - b64).norm() / max(float(b64.norm()), eps))


def dense_from_matvec(
    matvec: Callable[[Tensor], Tensor], dim: int, *, dtype: torch.dtype = torch.float64
) -> Tensor:
    """Materialise an operator by applying it to every basis vector (``dim`` products)."""
    cols = []
    for i in range(dim):
        e = torch.zeros(dim, dtype=dtype)
        e[i] = 1.0
        cols.append(matvec(e).detach().double())
    return torch.stack(cols, dim=1)


def dense_hessian_autograd(op: CurvatureOperator, names: Sequence[str]) -> Tensor:
    """``∇²L`` on the block ``names`` via ``torch.autograd.functional.hessian``.

    A genuinely independent reference: it goes through the functional Hessian
    path rather than through :class:`CurvatureOperator`'s jvp-of-grad or
    double-backward.
    """
    names = list(names)
    block = set(names)
    template = op.params
    x0 = pv.flatten(template, names).detach()

    def loss_of_flat(x: Tensor) -> Tensor:
        updated = pv.unflatten(x, template, names)
        # unflatten zero-fills outside the block; keep the frozen values there.
        return op.loss_at({k: (updated[k] if k in block else v) for k, v in template.items()})

    H = torch.autograd.functional.hessian(loss_of_flat, x0, vectorize=True)
    return H.reshape(x0.numel(), x0.numel()).double()


def central_difference_hvp(
    op: CurvatureOperator, v: ParamVector, *, h: float = 1e-5
) -> ParamVector:
    """``(∇L(θ+hv) − ∇L(θ−hv)) / 2h`` -- O(h²) accurate, round-off O(eps/h).

    In float64 the optimum is near ``h ≈ eps^(1/3)‖θ‖ ≈ 1e-5``; in float32 the
    two error sources never separate, which is why the ladder runs in float64.
    """
    params = op.params
    grad_fn = torch.func.grad(op.loss_at)
    gp = grad_fn(pv.axpy(h, v, params))
    gm = grad_fn(pv.axpy(-h, v, params))
    return {k: (gp[k] - gm[k]) / (2 * h) for k in gp}


def richardson_hvp(op: CurvatureOperator, v: ParamVector, *, h: float = 1e-4) -> ParamVector:
    """Richardson extrapolation of the central difference: O(h⁴) truncation.

    ``(4·D(h/2) − D(h)) / 3``. Used to show that the residual against autograd is
    truncation error, not a bug -- it must fall by ~16x when ``h`` halves.
    """
    d1 = central_difference_hvp(op, v, h=h)
    d2 = central_difference_hvp(op, v, h=h / 2)
    return {k: (4 * d2[k] - d1[k]) / 3 for k in d1}


def complex_step_grad(
    fn: Callable[[Tensor], Tensor], x: Tensor, *, h: float = 1e-20
) -> Tensor:
    """``∂f/∂x_i = Im f(x + i h e_i) / h`` -- exact to round-off, no cancellation.

    Requires ``fn`` to be analytic and to be implemented with complex-capable
    ops: ``tanh``, ``exp``, polynomials, ``matmul`` are fine; ``relu``, ``max``,
    ``abs`` and most reductions with branching are not. That limitation is
    intrinsic to the method, not a torch bug -- the complex step differentiates
    the analytic continuation, which does not exist at a kink.
    """
    x = x.detach().double()
    out = torch.zeros_like(x)
    for i in range(x.numel()):
        z = x.to(torch.complex128).clone()
        z[i] = z[i] + complex(0.0, h)
        out[i] = fn(z).imag / h
    return out


@dataclass
class VerificationResult:
    """Machine-readable rung of the ladder, for the report's summary table."""

    name: str
    value: float
    tolerance: float
    units: str = "rel"

    @property
    def passed(self) -> bool:
        return self.value <= self.tolerance

    def __str__(self) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        return f"{verdict} {self.name}: {self.value:.3e} <= {self.tolerance:.1e}"


def verify_operator(
    op: CurvatureOperator,
    names: Sequence[str],
    *,
    dense_tol: float = 1e-10,
    fd_tol: float = 1e-6,
    seed: int = 0,
) -> list[VerificationResult]:
    """Run rungs 2-3 on one block of ``op`` and return the measured residuals.

    Costs ``O(block_dim)`` curvature products -- intended for blocks of at most a
    few thousand parameters.
    """
    names = list(names)
    dim = op.block_dim(names)
    results: list[VerificationResult] = []

    dense_ref = dense_hessian_autograd(op, names)
    dense_op = dense_from_matvec(op.block_operator(names), dim)
    results.append(VerificationResult("hvp_vs_dense_hessian",
                                      rel_error(dense_op, dense_ref), dense_tol))
    results.append(
        VerificationResult("dense_symmetry", rel_error(dense_op, dense_op.T), dense_tol)
    )

    g = torch.Generator().manual_seed(seed)
    v = pv.restrict(pv.normal_like(op.params, g), names)
    exact = pv.flatten(op.matvec(v), names)
    fd = pv.flatten(richardson_hvp(op, v), names)
    results.append(VerificationResult("richardson_fd_vs_hvp", rel_error(fd, exact), fd_tol))
    return results
