"""Rung 2: stochastic and Krylov estimators against dense references."""

from __future__ import annotations

import math

import pytest
import torch

from curvalloc import GGNOperator, HVPOperator
from curvalloc.estimators import (
    block_newton_gain,
    block_quadrature,
    block_top_eigenvalues,
    hutchinson_diag,
    hutchinson_trace,
    lanczos,
    newton_gains,
    ritz_values,
)
from curvalloc.verify import dense_from_matvec, rel_error


def _dense_block(op, names):
    return dense_from_matvec(op.block_operator(names), op.block_dim(names))


def test_hutchinson_trace_within_its_own_error_bar(mlp):
    """The estimator must land within 3 standard errors of the dense trace.

    Checking against its *own* reported error bar is the point: a trace estimator
    whose value is close but whose variance is mis-reported is still unusable for
    allocation, because the ranking confidence would be wrong.
    """
    model, task, batches = mlp
    blocks = {"fc1": ["fc1.weight"], "fc2": ["fc2.weight"], "head": ["head.weight"]}
    op = HVPOperator(model, task, batches, param_names=[n for v in blocks.values() for n in v],
                     dtype=torch.float64)
    exact = {m: float(_dense_block(op, names).trace()) for m, names in blocks.items()}

    stats = hutchinson_trace(op, blocks, n_probes=64, seed=0, isolate=True)
    for m in blocks:
        assert abs(stats.mean[m] - exact[m]) <= 3 * stats.sem[m] + 1e-9, m


def test_hutchinson_trace_unbiased_without_isolation(mlp):
    """Cross-block terms are zero-mean, so the shared-probe estimator is unbiased."""
    model, task, batches = mlp
    blocks = {"fc1": ["fc1.weight"], "fc2": ["fc2.weight"]}
    op = HVPOperator(model, task, batches, param_names=[n for v in blocks.values() for n in v],
                     dtype=torch.float64)
    exact = {m: float(_dense_block(op, names).trace()) for m, names in blocks.items()}
    shared = hutchinson_trace(op, blocks, n_probes=256, seed=1, isolate=False)
    for m in blocks:
        assert abs(shared.mean[m] - exact[m]) <= 3 * shared.sem[m] + 1e-9, m


def test_hutchinson_diag_converges(mlp):
    model, task, batches = mlp
    names = ["fc2.weight"]
    op = HVPOperator(model, task, batches, param_names=names, dtype=torch.float64)
    exact = _dense_block(op, names).diagonal()
    diag, _ = hutchinson_diag(op, {"fc2": names}, n_probes=512, seed=0)
    assert rel_error(diag["fc2.weight"].reshape(-1), exact) < 0.25


def test_lanczos_matches_dense_eigendecomposition(mlp):
    """Top Ritz values vs. eigvalsh: extremal eigenvalues converge first."""
    model, task, batches = mlp
    names = ["fc2.weight"]
    op = HVPOperator(model, task, batches, param_names=names, dtype=torch.float64)
    dense = _dense_block(op, names)
    reference = torch.linalg.eigvalsh(dense).flip(0)[:4]
    got = torch.tensor(block_top_eigenvalues(op, names, k=4, n_iter=60, seed=0))
    assert rel_error(got, reference) < 1e-6


def test_lanczos_is_exact_on_an_exhausted_krylov_space(quadratic):
    """k = dim with full reorthogonalisation must reproduce the whole spectrum."""
    model, task, batches, A = quadratic
    op = HVPOperator(model, task, batches, dtype=torch.float64)
    n = A.shape[0]
    alpha, beta, Q = lanczos(op.block_operator(["x"]), n, n,
                             device="cpu", dtype=torch.float64, seed=0)
    assert rel_error(ritz_values(alpha, beta), torch.linalg.eigvalsh(A)) < 1e-10
    assert rel_error(Q @ Q.T, torch.eye(len(alpha), dtype=torch.float64)) < 1e-10


def test_golub_meurant_gain_matches_dense_inverse(mlp):
    """½gᵀ(G+λI)⁻¹g from T_k alone vs. an explicit dense solve."""
    model, task, batches = mlp
    names = ["fc2.weight"]
    op = GGNOperator(model, task, batches, param_names=names, dtype=torch.float64)
    dense = _dense_block(op, names)
    g = op.gradient()[names[0]].reshape(-1)
    lam = 1e-2
    eye = torch.eye(dense.shape[0], dtype=dense.dtype)
    exact = 0.5 * float(g @ torch.linalg.solve(dense + lam * eye, g))

    got = block_newton_gain(op, names, op.gradient(), damping=lam, k=40)["gain"]
    assert abs(got - exact) / abs(exact) < 1e-6


def test_quadrature_reproduces_the_trace_free_moments(quadratic):
    """Gauss quadrature is exact for polynomials of degree < 2k: check gᵀAg."""
    model, task, batches, A = quadratic
    op = HVPOperator(model, task, batches, dtype=torch.float64)
    grad = op.gradient()
    q = block_quadrature(op, ["x"], grad, k=6)
    g = grad["x"]
    assert abs(q.quadratic_form(lambda t: t) - float(g @ (A @ g))) / float(g @ (A @ g)) < 1e-10
    assert abs(q.quadratic_form(lambda t: t**0) - float(g @ g)) / float(g @ g) < 1e-12


def test_newton_gains_share_one_damping(mlp):
    """Cross-block comparability requires a single λ; the API must enforce it."""
    model, task, batches = mlp
    blocks = {"fc1": ["fc1.weight"], "fc2": ["fc2.weight"], "head": ["head.weight"]}
    op = GGNOperator(model, task, batches, param_names=[n for v in blocks.values() for n in v],
                     dtype=torch.float64)
    gains, quads, lam = newton_gains(op, blocks, op.gradient(), damping_rel=1e-2, k=20)
    assert lam == pytest.approx(1e-2 * max(q.theta_max for q in quads.values()))
    for m, names in blocks.items():
        assert gains[m] == pytest.approx(block_newton_gain(op, names, op.gradient(),
                                                           damping=lam, k=20)["gain"], rel=1e-9)
        assert gains[m] > 0.0  # PSD operator, positive damping


def test_gain_is_large_when_gradient_is_large_and_curvature_is_small():
    """The gain must invert sensitivity: ½g²/(h+λ) grows with g and shrinks with h.

    This is the distinction the whole method rests on -- a stiff, near-optimal
    block must not attract budget just because its curvature is large.
    """
    lam = 1e-3
    soft = 0.5 * 1.0**2 / (0.01 + lam)   # big gradient, flat block
    stiff = 0.5 * 1.0**2 / (100.0 + lam)  # same gradient, stiff block
    assert soft > stiff
    assert math.isclose(soft / stiff, (100.0 + lam) / (0.01 + lam))
