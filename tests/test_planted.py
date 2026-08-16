"""Exact single-module repairs for the planted-sensitivity benchmark."""

from __future__ import annotations

import pytest
import torch
from case_studies.cs1_algorithmic.planted import (
    TASK_VARIANTS,
    WEIGHT_VARIANTS,
    TrialResult,
    corrupt_module,
    summarise,
)
from case_studies.cs1_algorithmic.tasks import Relabelled, build_task

from curvalloc.models import TinyTransformer, TinyTransformerConfig


@pytest.fixture
def model_and_task():
    torch.manual_seed(0)
    task = build_task("mod97_add")
    model = TinyTransformer(
        TinyTransformerConfig(
            vocab_size=task.vocab_size, d_model=32, n_heads=2, n_layers=2, max_seq=task.seq_len
        )
    ).eval()
    return model, task


def _accuracy(model, task, n=512, seed=7):
    return task.metrics(model, task.sample(n, torch.Generator().manual_seed(seed)))["accuracy"]


# Renaming answer tokens is exactly undone by permuting unembed's rows.
#
# Nothing upstream of the unembedding is touched, so "budget belongs at
# unembed" is provable rather than plausible.
def test_target_relabelling_is_fixed_by_the_unembedding_alone(model_and_task):
    model, task = model_and_task
    relabelled = Relabelled(task, "target", seed=3)
    assert relabelled.expected_module == "unembed"

    before = _accuracy(model, task)
    assert _accuracy(model, relabelled) < before  # the relabelling really bites

    with torch.no_grad():
        fixed = model.unembed.weight.clone()
        fixed[relabelled.permutation] = model.unembed.weight
        model.unembed.weight.copy_(fixed)

    assert _accuracy(model, relabelled) == pytest.approx(before)


# Renaming input tokens is exactly undone by permuting the embedding rows.
def test_input_relabelling_is_fixed_by_the_embedding_alone(model_and_task):
    model, task = model_and_task
    relabelled = Relabelled(task, "input", seed=3)
    assert relabelled.expected_module == "tok_emb"

    before = _accuracy(model, task)
    with torch.no_grad():
        fixed = model.tok_emb.weight.clone()
        fixed[relabelled.permutation] = model.tok_emb.weight
        model.tok_emb.weight.copy_(fixed)

    assert _accuracy(model, relabelled) == pytest.approx(before)


def test_relabelling_touches_exactly_one_side(model_and_task):
    _, task = model_and_task
    seed = 1
    plain = task.sample(64, torch.Generator().manual_seed(seed))
    target = Relabelled(task, "target", seed=0).sample(64, torch.Generator().manual_seed(seed))
    inputs = Relabelled(task, "input", seed=0).sample(64, torch.Generator().manual_seed(seed))

    assert torch.equal(target["input_ids"], plain["input_ids"])
    assert not torch.equal(target["targets"], plain["targets"])
    assert torch.equal(inputs["targets"], plain["targets"])
    assert not torch.equal(inputs["input_ids"], plain["input_ids"])


def test_relabelling_is_a_bijection_so_the_task_stays_learnable(model_and_task):
    _, task = model_and_task
    perm = Relabelled(task, "target", seed=5).permutation
    assert sorted(perm.tolist()) == list(range(task.vocab_size))


# Why the weight family cannot gate P2.
#
# A row permutation changes the weight matrix by `PW - W`, which is
# generically full-rank. A rank-r adapter on that one module therefore cannot
# undo it, and distributed compensation elsewhere is a legitimate alternative
# repair. That is a property of the corruption, not a profiler failure.
def test_weight_corruption_has_no_exact_low_rank_repair(model_and_task):
    model, _ = model_and_task
    target = "blocks.0.mlp.fc_in"
    original = dict(model.named_modules())[target].weight.detach().clone()
    corrupt_module(model, target, "permute_rows", 1.0, torch.Generator().manual_seed(0))
    delta = dict(model.named_modules())[target].weight.detach() - original

    rank = torch.linalg.matrix_rank(delta.double())
    assert rank > 8, f"expected a near-full-rank delta, got rank {int(rank)}"


@pytest.mark.parametrize("kind", WEIGHT_VARIANTS)
def test_every_weight_corruption_actually_changes_the_weights(model_and_task, kind):
    model, _ = model_and_task
    target = "blocks.0.attn.q_proj"
    before = dict(model.named_modules())[target].weight.detach().clone()
    corrupt_module(model, target, kind, 0.5, torch.Generator().manual_seed(0))
    after = dict(model.named_modules())[target].weight.detach()
    assert not torch.equal(before, after)


def test_unknown_corruption_is_rejected(model_and_task):
    model, _ = model_and_task
    with pytest.raises(ValueError, match="unknown corruption"):
        corrupt_module(model, "blocks.0.attn.q_proj", "melt", 1.0, torch.Generator())


def _trial(expected, picked, share, trial=0, max_share=1.0):
    return TrialResult(
        trial=trial,
        variant="label_permute",
        expected=expected,
        top1={"ggn": picked},
        expected_rank={"ggn": 1 if picked == expected else 4},
        budget_fraction={"twostage": share},
        rank_saturation={"twostage": 1.0},
        max_budget_share=max_share,
        accuracy_before=1.0,
        accuracy_after=0.0,
    )


def test_p2_passes_only_when_both_criteria_are_met():
    perfect = [_trial("unembed", "unembed", 0.9, i) for i in range(20)]
    assert summarise(perfect, ["ggn"], gating=True)["P2"]["preregistered"]["pass"]

    # Right module, but the allocator will not spend on it.
    stingy = [_trial("unembed", "unembed", 0.1, i) for i in range(20)]
    assert not summarise(stingy, ["ggn"], gating=True)["P2"]["preregistered"]["pass"]

    # Budget lands on it often enough, but the ranking is wrong too often.
    misses = [
        _trial("unembed", "unembed" if i < 15 else "blocks.0.mlp.fc_in", 0.9, i) for i in range(20)
    ]
    assert not summarise(misses, ["ggn"], gating=True)["P2"]["preregistered"]["pass"]


# Even a perfect weight-family run must not claim the gate.
def test_weight_family_never_reports_a_p2_pass():
    perfect = [_trial("blocks.0.mlp.fc_in", "blocks.0.mlp.fc_in", 0.9, i) for i in range(20)]
    summary = summarise(perfect, ["ggn"], gating=False)
    assert summary["signals"]["ggn"]["top1_rate"] == 1.0
    assert not summary["P2"]["preregistered"]["pass"]


# A cheap expected module cannot take 60% of B even at its rank cap.
#
# Without this flag the preregistered criterion looks like an allocator failure
# when it is really an arithmetic impossibility, so the summary reports both.
def test_summary_flags_an_unreachable_budget_criterion():
    cheap = [_trial("unembed", "unembed", 0.08, i, max_share=0.082) for i in range(20)]
    diag = summarise(cheap, ["ggn"], gating=True)["P2"]["diagnostics"]
    assert not diag["budget_share_criterion_attainable"]
    assert diag["max_reachable_budget_share"] == pytest.approx(0.082)
    assert diag["twostage_rank_saturation"] == 1.0  # allocator did all it could

    expensive = [
        _trial("blocks.0.mlp.fc_in", "blocks.0.mlp.fc_in", 0.7, i, max_share=0.9) for i in range(20)
    ]
    assert summarise(expensive, ["ggn"], gating=True)["P2"]["diagnostics"][
        "budget_share_criterion_attainable"
    ]


def test_variant_families_are_disjoint():
    assert not set(TASK_VARIANTS) & set(WEIGHT_VARIANTS)
