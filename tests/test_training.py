"""Bitwise training reproducibility and task correctness."""

from __future__ import annotations

import pytest
import torch
from case_studies.cs1_algorithmic.tasks import build_task, make_probe_task

from curvalloc.models import TinyTransformer, TinyTransformerConfig
from curvalloc.training import JsonlLogger, TrainConfig, set_determinism, train


def _run(seed: int, steps: int = 12) -> list[float]:
    task = build_task("sort8")
    gen = set_determinism(seed)
    model = TinyTransformer(
        TinyTransformerConfig(
            vocab_size=task.vocab_size, d_model=32, n_heads=2, n_layers=2, max_seq=task.seq_len
        )
    )
    logger = JsonlLogger(None)
    train(
        model,
        task.stream(16, gen),
        task.loss,
        TrainConfig(steps=steps, log_every=1, eval_every=0, warmup=2, seed=seed),
        logger=logger,
    )
    return [r["train_loss"] for r in logger.records if "train_loss" in r]


def test_training_is_bitwise_reproducible():
    a, b = _run(0), _run(0)
    assert a == b, "loss curves differ bit-for-bit"


def test_seed_actually_changes_the_run():
    assert _run(0) != _run(1)


def test_task_batches_are_seed_determined():
    task = build_task("mod97_add")
    x = task.sample(8, torch.Generator().manual_seed(5))
    y = task.sample(8, torch.Generator().manual_seed(5))
    assert torch.equal(x["input_ids"], y["input_ids"])


def test_modular_task_targets_are_correct():
    task = build_task("mod97_add")
    batch = task.sample(64, torch.Generator().manual_seed(0))
    a = batch["input_ids"][:, 0]
    b = batch["input_ids"][:, 2]
    answer = batch["targets"][batch["loss_mask"].bool()]
    assert torch.equal(answer, (a + b) % 97)


def test_sorting_task_targets_are_sorted():
    task = build_task("sort8")
    batch = task.sample(32, torch.Generator().manual_seed(0))
    x = batch["input_ids"][:, :8]
    y = batch["targets"][batch["loss_mask"].bool()].reshape(32, 8)
    assert torch.equal(y, torch.sort(x, dim=1).values)


# AdaLoRA's `|w*gradw|` needs the window after backward and before the step.
#
# A hook on the loss tensor fires too early (grads are still None), which is
# why the callback lives in the training loop instead.
def test_post_backward_sees_populated_gradients():
    task = build_task("sort8")
    gen = set_determinism(0)
    model = TinyTransformer(
        TinyTransformerConfig(
            vocab_size=task.vocab_size, d_model=32, n_heads=2, n_layers=2, max_seq=task.seq_len
        )
    )
    seen: list[tuple[int, bool]] = []

    def check(m, step):
        grads = [p.grad for p in m.parameters() if p.requires_grad]
        seen.append((step, all(g is not None and torch.isfinite(g).all() for g in grads)))

    train(
        model,
        task.stream(8, gen),
        task.loss,
        TrainConfig(steps=3, log_every=0, eval_every=0, warmup=1),
        post_backward=check,
    )
    assert [s for s, _ in seen] == [0, 1, 2]
    assert all(ok for _, ok in seen)


# The ProbeTask split must reproduce the training loss exactly.
def test_probe_task_loss_matches_task_loss():
    task = build_task("sort8")
    probe = make_probe_task(task)
    model = TinyTransformer(
        TinyTransformerConfig(
            vocab_size=task.vocab_size, d_model=32, n_heads=2, n_layers=2, max_seq=task.seq_len
        )
    ).eval()
    batch = task.sample(8, torch.Generator().manual_seed(1))
    assert torch.allclose(probe.loss(model, batch), task.loss(model, batch))
    assert probe.batch_size(batch) == 8


# Batching the held-out set must not change the number it reports.
def test_metrics_over_matches_a_single_equivalent_batch():
    task = build_task("sort8")
    model = TinyTransformer(
        TinyTransformerConfig(
            vocab_size=task.vocab_size, d_model=32, n_heads=2, n_layers=2, max_seq=task.seq_len
        )
    ).eval()
    big = task.sample(96, torch.Generator().manual_seed(4))
    parts = [{k: v[i : i + 32] for k, v in big.items()} for i in range(0, 96, 32)]

    one = task.metrics(model, big)
    many = task.metrics_over(model, parts)
    assert many["accuracy"] == pytest.approx(one["accuracy"], abs=1e-9)
    assert many["loss"] == pytest.approx(one["loss"], abs=1e-6)


def test_eval_batches_are_fixed_by_seed():
    task = build_task("sort8")
    a = task.eval_batches(256, 64, seed=11)
    b = task.eval_batches(256, 64, seed=11)
    c = task.eval_batches(256, 64, seed=12)
    assert len(a) == 4
    assert all(torch.equal(x["input_ids"], y["input_ids"]) for x, y in zip(a, b, strict=True))
    assert not torch.equal(a[0]["input_ids"], c[0]["input_ids"])
