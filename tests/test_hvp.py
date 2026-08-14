"""Verification ladder rungs 1, 2 and 5: the curvature operators themselves."""

from __future__ import annotations

import pytest
import torch

from curvalloc import GGNOperator, HVPOperator
from curvalloc.hvp import default_lora_targets
from curvalloc.verify import dense_from_matvec, dense_hessian_autograd, rel_error

MODES = ("fwd_over_rev", "double_backward")


# --------------------------------------------------------------------- rung 1


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("op_cls", [HVPOperator, GGNOperator])
def test_quadratic_hvp_is_exact(quadratic, mode, op_cls):
    """For ½xᵀAx both the Hessian and the GGN equal A, to machine precision."""
    model, task, batches, A = quadratic
    op = op_cls(model, task, batches, mode=mode, dtype=torch.float64)
    dense = dense_from_matvec(op.block_operator(["x"]), A.shape[0])
    assert rel_error(dense, A) < 1e-14


def test_quadratic_gradient_is_exact(quadratic):
    model, task, batches, A = quadratic
    op = HVPOperator(model, task, batches, dtype=torch.float64)
    assert rel_error(op.gradient()["x"], A @ model.x.detach()) < 1e-14


# --------------------------------------------------------------------- rung 2


def test_hvp_matches_dense_hessian(mlp):
    """Matrix-free HVP vs. torch.autograd.functional.hessian on a 3k-param MLP."""
    model, task, batches = mlp
    names = ["fc2.weight"]
    op = HVPOperator(model, task, batches, param_names=names, dtype=torch.float64)
    dense = dense_from_matvec(op.block_operator(names), op.block_dim(names))
    reference = dense_hessian_autograd(op, names)
    assert rel_error(dense, reference) < 1e-10
    assert rel_error(dense, dense.T) < 1e-10


def test_ggn_is_psd_and_bounded_by_nothing_silly(mlp):
    """The GGN must be PSD; the Hessian generally is not, and that is the point."""
    model, task, batches = mlp
    names = ["fc2.weight"]
    ggn = GGNOperator(model, task, batches, param_names=names, dtype=torch.float64)
    dense = dense_from_matvec(ggn.block_operator(names), ggn.block_dim(names))
    eigs = torch.linalg.eigvalsh((dense + dense.T) / 2)
    assert float(eigs.min()) > -1e-10 * max(float(eigs.max()), 1.0)


def test_block_restriction_is_a_principal_submatrix(mlp):
    """H restricted to a block equals the corresponding block of the full H."""
    model, task, batches = mlp
    all_names = ["fc1.weight", "fc2.weight"]
    op = HVPOperator(model, task, batches, param_names=all_names, dtype=torch.float64)
    full = dense_from_matvec(op.block_operator(all_names), op.block_dim(all_names))
    n1 = op.block_dim(["fc1.weight"])
    sub = dense_from_matvec(op.block_operator(["fc1.weight"]), n1)
    assert rel_error(sub, full[:n1, :n1]) < 1e-12


# --------------------------------------------------------------------- rung 5


@pytest.mark.parametrize("op_cls", [HVPOperator, GGNOperator])
def test_cross_mode_agreement_on_transformer(tiny_transformer, op_cls):
    """fwd_over_rev and double_backward exercise disjoint autograd machinery."""
    model, task, batches = tiny_transformer
    names = list(default_lora_targets(model))[:3]
    params = [f"{n}.weight" for n in names]
    ops = {
        mode: op_cls(model, task, batches, param_names=params, mode=mode) for mode in MODES
    }
    torch.manual_seed(1)
    v = {k: torch.randn_like(t) for k, t in ops[MODES[0]].params.items()}
    a = ops["fwd_over_rev"].matvec(v)
    b = ops["double_backward"].matvec(v)
    for k in a:
        assert rel_error(a[k], b[k]) < 2e-5, k


def test_batch_partition_invariance(tiny_transformer):
    """The probe-set loss is a size-weighted mean, so rechunking must not matter."""
    model, task, batches = tiny_transformer
    merged = (torch.cat([b[0] for b in batches]), torch.cat([b[1] for b in batches]))
    params = ["blocks.0.attn.q_proj.weight"]
    op_split = HVPOperator(model, task, batches, param_names=params)
    op_merged = HVPOperator(model, task, [merged], param_names=params)
    torch.manual_seed(2)
    v = {k: torch.randn_like(t) for k, t in op_split.params.items()}
    assert rel_error(op_split.matvec(v)[params[0]], op_merged.matvec(v)[params[0]]) < 1e-5


def test_operator_does_not_mutate_the_caller_model(tiny_transformer):
    model, task, batches = tiny_transformer
    before = {k: v.clone() for k, v in model.state_dict().items()}
    flags = [p.requires_grad for p in model.parameters()]
    op = HVPOperator(model, task, batches, param_names=["blocks.0.mlp.fc_in.weight"])
    op.matvec(op.params)
    assert flags == [p.requires_grad for p in model.parameters()]
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k])
