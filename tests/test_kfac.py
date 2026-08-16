"""K-FAC scaling and rank-constrained gains against exact references."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from curvalloc import ProbeTask, collect_kfac
from curvalloc.kfac import KFACFactors

VOCAB, DIM, CLASSES = 11, 6, 4
BATCH, POSITIONS = 16, 5


# Embedding then linear, scored independently at every position.
class PerRowModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, DIM)
        self.out = nn.Linear(DIM, CLASSES)

    def forward(self, ids):
        return self.out(torch.tanh(self.emb(ids)))


@pytest.fixture
def setup():
    torch.manual_seed(0)
    model = PerRowModel()
    task = ProbeTask(
        outputs=lambda m, b: m(b[0]).reshape(-1, CLASSES),
        criterion=lambda o, b: nn.functional.cross_entropy(o, b[1].reshape(-1)),
    )
    ids = torch.randint(0, VOCAB, (BATCH, POSITIONS))
    labels = torch.randint(0, CLASSES, (BATCH, POSITIONS))
    return model, task, [(ids, labels)]


def _per_row_mean_sq_grad(model, task, ids, labels, name):
    total = 0.0
    for i in range(ids.shape[0]):
        for t in range(ids.shape[1]):
            model.zero_grad()
            task.loss(model, (ids[i : i + 1, t : t + 1], labels[i : i + 1, t : t + 1])).backward()
            total += float(dict(model.named_modules())[name].weight.grad.pow(2).sum())
    return total / ids.numel()


# For an embedding the Kronecker form is not an approximation.
#
# The per-sample gradient is exactly `e_idx Ds^T`, a genuine rank-one outer
# product of independent pieces, so `tr(A)tr(B)` should hit the empirical
# value rather than merely approximate it. The tolerance is set by float32
# accumulation in the reference loop, not by the method; contrast the 5% the
# linear layer needs.
def test_embedding_trace_is_exact(setup):
    model, task, batches = setup
    factors = collect_kfac(model, task, batches, ["emb"])
    ids, labels = batches[0]
    reference = _per_row_mean_sq_grad(model, task, ids, labels, "emb")
    assert factors["emb"].trace() == pytest.approx(reference, rel=1e-6)


def test_linear_trace_matches_within_the_independence_approximation(setup):
    model, task, batches = setup
    factors = collect_kfac(model, task, batches, ["out"])
    ids, labels = batches[0]
    reference = _per_row_mean_sq_grad(model, task, ids, labels, "out")
    assert factors["out"].trace() == pytest.approx(reference, rel=0.05)


# A one-hot input has E[a a^T] = diag(frequency); nothing else is possible.
def test_embedding_output_factor_is_the_token_frequency(setup):
    model, task, batches = setup
    factors = collect_kfac(model, task, batches, ["emb"])
    ids = batches[0][0]
    freq = torch.bincount(ids.reshape(-1), minlength=VOCAB).double() / ids.numel()
    assert torch.allclose(factors["emb"].b_eigs, freq.sort(descending=True).values)
    assert float(factors["emb"].b_eigs.sum()) == pytest.approx(1.0)


def test_factor_shapes_follow_the_weight(setup):
    model, task, batches = setup
    factors = collect_kfac(model, task, batches, ["emb", "out"])
    for name, factor in factors.items():
        rows, cols = dict(model.named_modules())[name].weight.shape
        assert (factor.d_out, factor.d_in) == (rows, cols)


def test_spectrum_is_sorted_and_truncates_consistently(setup):
    model, task, batches = setup
    factor = collect_kfac(model, task, batches, ["out"])["out"]
    full = factor.spectrum()
    assert full.numel() == factor.d_in * factor.d_out
    assert torch.all(full[:-1] >= full[1:])
    assert torch.allclose(factor.spectrum(top=5), full[:5])
    assert factor.rank_value(1) == pytest.approx(float(full[0]))


def test_effective_rank_is_within_bounds(setup):
    model, task, batches = setup
    factor = collect_kfac(model, task, batches, ["out"])["out"]
    assert 1 <= factor.effective_rank(0.99) <= factor.d_in * factor.d_out


def test_unsupported_module_is_rejected(setup):
    model, task, batches = setup
    model.norm = nn.LayerNorm(DIM)
    with pytest.raises(TypeError, match="expected nn.Linear or nn.Embedding"):
        collect_kfac(model, task, batches, ["norm"])


def test_collection_leaves_no_hooks_or_gradients_behind(setup):
    model, task, batches = setup
    collect_kfac(model, task, batches, ["emb", "out"])
    assert all(p.grad is None for p in model.parameters())
    assert not model.emb._forward_hooks
    assert not model.out._forward_hooks


def test_rank_gain_spectrum_matches_exact_rank_constrained_quadratic():
    torch.manual_seed(4)
    qa, _ = torch.linalg.qr(torch.randn(5, 5, dtype=torch.float64))
    qb, _ = torch.linalg.qr(torch.randn(4, 4, dtype=torch.float64))
    a_eigs = torch.tensor([5.0, 3.0, 1.0, 0.4, 0.1], dtype=torch.float64)
    b_eigs = torch.tensor([4.0, 2.0, 0.7, 0.2], dtype=torch.float64)
    factor = KFACFactors(
        name="synthetic",
        a_eigs=a_eigs,
        b_eigs=b_eigs,
        a_vecs=qa,
        b_vecs=qb,
        n_samples=1,
    )
    gradient = torch.randn(4, 5, dtype=torch.float64)
    damping_rel = 0.05
    gains = factor.rank_gain_spectrum(gradient, damping_rel=damping_rel)

    A = qa @ torch.diag(a_eigs + damping_rel * a_eigs.max()) @ qa.T
    B = qb @ torch.diag(b_eigs + damping_rel * b_eigs.max()) @ qb.T
    A_inv_sqrt = qa @ torch.diag((a_eigs + damping_rel * a_eigs.max()).rsqrt()) @ qa.T
    B_inv_sqrt = qb @ torch.diag((b_eigs + damping_rel * b_eigs.max()).rsqrt()) @ qb.T
    whitened = B_inv_sqrt @ gradient @ A_inv_sqrt
    u, s, vh = torch.linalg.svd(whitened, full_matrices=False)

    assert torch.allclose(gains, 0.5 * s.square(), atol=1e-12, rtol=1e-12)
    for rank in (1, 2, 4):
        z = -(u[:, :rank] * s[:rank]) @ vh[:rank]
        update = B_inv_sqrt @ z @ A_inv_sqrt
        quadratic = (gradient * update).sum() + 0.5 * torch.trace(B @ update @ A @ update.T)
        assert -quadratic == pytest.approx(float(gains[:rank].sum()), rel=1e-10, abs=1e-10)
        assert int(torch.linalg.matrix_rank(update)) == rank


def test_rank_gain_spectrum_uses_gradient_alignment():
    eye = torch.eye(2, dtype=torch.float64)
    factor = KFACFactors(
        name="aligned",
        a_eigs=torch.tensor([100.0, 1.0]),
        b_eigs=torch.tensor([100.0, 1.0]),
        a_vecs=eye,
        b_vecs=eye,
        n_samples=1,
    )
    stiff_zero_gradient = torch.tensor([[0.0, 0.0], [0.0, 1.0]])
    gains = factor.rank_gain_spectrum(stiff_zero_gradient, damping_rel=0.0)
    # Raw K-FAC curvature would rank the (0, 0) direction first, but its gradient
    # is zero.  Rank gain correctly assigns all value to the soft (1, 1) direction.
    assert gains.tolist() == pytest.approx([0.5, 0.0])
