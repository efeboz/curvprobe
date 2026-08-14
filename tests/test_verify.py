"""Rungs 3 and 4: arithmetic differentiation as an independent check on autograd.

Rung 3 (central differences) checks the *second* derivative: does the HVP equal a
difference of gradients? Rung 4 (complex step) checks the *first* derivative
without subtractive cancellation, which is what separates a genuine
implementation error from finite-difference truncation error.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.func import functional_call

from curvalloc import HVPOperator
from curvalloc import paramvec as pv
from curvalloc.verify import (
    central_difference_hvp,
    complex_step_grad,
    rel_error,
    richardson_hvp,
    verify_operator,
)


def test_central_difference_matches_hvp(mlp):
    model, task, batches = mlp
    names = ["fc2.weight"]
    op = HVPOperator(model, task, batches, param_names=names, dtype=torch.float64)
    torch.manual_seed(0)
    v = {k: torch.randn_like(t) for k, t in op.params.items()}
    exact = op.matvec(v)[names[0]]
    assert rel_error(central_difference_hvp(op, v, h=1e-5)[names[0]], exact) < 1e-7
    assert rel_error(richardson_hvp(op, v, h=1e-4)[names[0]], exact) < 1e-9


def test_central_difference_error_is_second_order(mlp):
    """Halving h must cut the residual ~4x while round-off is still negligible.

    If it does not, the residual is not truncation error and something is wrong.
    """
    model, task, batches = mlp
    names = ["fc1.weight"]
    op = HVPOperator(model, task, batches, param_names=names, dtype=torch.float64)
    torch.manual_seed(0)
    v = {k: torch.randn_like(t) for k, t in op.params.items()}
    exact = op.matvec(v)[names[0]]
    e1 = rel_error(central_difference_hvp(op, v, h=1e-3)[names[0]], exact)
    e2 = rel_error(central_difference_hvp(op, v, h=5e-4)[names[0]], exact)
    assert 3.0 < e1 / e2 < 5.0


def test_complex_step_matches_autograd_gradient(mlp):
    """Complex step on an analytic sub-network: exact to round-off, no h tuning.

    A squared-error criterion replaces cross-entropy here on purpose:
    ``log_softmax`` subtracts a running max, which is not analytic and would make
    the complex step silently wrong rather than merely inaccurate. Documenting
    that boundary is the point of this rung -- it mirrors real AD practice.
    """
    model, _, batches = mlp
    x = batches[0][0]
    target = torch.randn(x.shape[0], 3, dtype=torch.float64)
    names = ["fc1.weight", "fc1.bias"]
    template = {n: p.detach() for n, p in model.named_parameters() if n in set(names)}
    frozen = {n: p.detach() for n, p in model.named_parameters() if n not in set(names)}

    def loss_of_flat(flat: torch.Tensor) -> torch.Tensor:
        block = pv.unflatten(flat, {k: v.to(flat.dtype) for k, v in template.items()}, names)
        state = {**{k: v.to(flat.dtype) for k, v in frozen.items()}, **block}
        out = functional_call(model, state, (x.to(flat.dtype),))
        return 0.5 * (out - target.to(flat.dtype)).pow(2).mean()

    x0 = pv.flatten(template, names)
    cs = complex_step_grad(loss_of_flat, x0, h=1e-30)

    x0_ad = x0.clone().requires_grad_(True)
    ad = torch.autograd.grad(loss_of_flat(x0_ad), x0_ad)[0]
    assert rel_error(cs, ad) < 1e-12


def test_complex_step_is_documented_as_inapplicable_to_relu():
    """ReLU has no analytic continuation at 0; the complex step must not be trusted.

    Asserted rather than merely written down, so the limitation cannot silently
    stop being true if torch changes its complex coverage.
    """
    relu = nn.ReLU()
    z = torch.tensor([-0.5 + 1e-30j], dtype=torch.complex128)
    with pytest.raises((RuntimeError, NotImplementedError)):
        relu(z)


@pytest.mark.slow
def test_verify_operator_reports_all_rungs(mlp):
    model, task, batches = mlp
    op = HVPOperator(model, task, batches, param_names=["fc1.weight"], dtype=torch.float64)
    results = verify_operator(op, ["fc1.weight"])
    assert {r.name for r in results} == {
        "hvp_vs_dense_hessian", "dense_symmetry", "richardson_fd_vs_hvp"
    }
    assert all(r.passed for r in results), [str(r) for r in results]
