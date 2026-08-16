"""AdaLoRA initialization, scheduling, and budget accounting."""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from curvalloc.adalora import (
    AdaLoRAConfig,
    AdaLoRAController,
    AdaLoRALinear,
    inject_adalora,
    orthogonality_penalty,
    target_rank_for_budget,
)
from curvalloc.models import TinyTransformer, TinyTransformerConfig
from curvalloc.verify import rel_error


@pytest.fixture
def adapted():
    torch.manual_seed(0)
    model = TinyTransformer(
        TinyTransformerConfig(vocab_size=17, d_model=32, n_heads=2, n_layers=2, max_seq=8)
    )
    targets = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    reference = copy.deepcopy(model).eval()
    inject_adalora(model, targets, init_rank=8)
    return model.eval(), reference, targets


def test_identity_at_init(adapted):
    model, reference, _ = adapted
    x = torch.randint(0, 17, (3, 8))
    assert rel_error(model(x), reference(x)) == 0.0


def test_schedule_decays_to_the_target_budget(adapted):
    model, _, targets = adapted
    cfg = AdaLoRAConfig(
        total_steps=100,
        target_total_rank=len(targets) * 2,
        init_rank=8,
        warmup_steps=10,
        final_steps=10,
    )
    ctrl = AdaLoRAController(model, cfg)
    assert ctrl.budget_at(0) == ctrl.initial_budget
    assert ctrl.budget_at(cfg.total_steps) == cfg.target_total_rank
    trajectory = [ctrl.budget_at(t) for t in range(cfg.total_steps + 1)]
    assert trajectory == sorted(trajectory, reverse=True)  # monotone decreasing


def test_masking_reaches_the_budget_and_is_score_ordered(adapted):
    model, _, targets = adapted
    cfg = AdaLoRAConfig(
        total_steps=20,
        target_total_rank=len(targets),
        init_rank=8,
        warmup_steps=0,
        final_steps=0,
        mask_interval=1,
    )
    ctrl = AdaLoRAController(model, cfg)
    x = torch.randint(0, 17, (4, 8))
    for step in range(1, cfg.total_steps + 1):
        loss = model(x).square().mean() + cfg.orth_weight * orthogonality_penalty(model)
        model.zero_grad(set_to_none=True)
        loss.backward()
        active = ctrl.update(step)
    assert active == cfg.target_total_rank
    assert ctrl.trainable_parameters() > 0


def test_cost_aware_masking_nearly_saturates_parameter_budget(adapted):
    model, _, _ = adapted
    costs = [
        m.base.in_features + m.base.out_features + 1
        for m in model.modules()
        if isinstance(m, AdaLoRALinear)
    ]
    target = sum(costs) * 2
    cfg = AdaLoRAConfig(
        total_steps=4,
        target_total_rank=1,
        init_rank=8,
        warmup_steps=0,
        final_steps=0,
        mask_interval=1,
        target_parameter_budget=target,
    )
    ctrl = AdaLoRAController(model, cfg)
    x = torch.randint(0, 17, (4, 8))
    for step in range(1, cfg.total_steps + 1):
        loss = model(x).square().mean() + cfg.orth_weight * orthogonality_penalty(model)
        model.zero_grad(set_to_none=True)
        loss.backward()
        ctrl.update(step)
    used = ctrl.trainable_parameters()
    assert used <= target
    assert target - used < min(costs)
    assert ctrl.parameter_budget_at(cfg.total_steps) == target


def test_orthogonality_penalty_is_zero_for_orthonormal_factors():
    base = nn.Linear(8, 8, bias=False)
    layer = AdaLoRALinear(base, r=4, alpha=8.0)
    with torch.no_grad():
        layer.lora_P.copy_(torch.linalg.qr(torch.randn(8, 4))[0])
        layer.lora_Q.copy_(torch.linalg.qr(torch.randn(8, 4))[0].T)
    model = nn.Sequential(layer)
    assert float(orthogonality_penalty(model).detach()) < 1e-10


def test_budget_matching_is_conservative():
    shapes = [(64, 64)] * 10
    budget = 10 * 8 * (64 + 64)  # what uniform LoRA rank 8 would cost
    r = target_rank_for_budget(shapes, budget)
    assert sum(r * (a + b + 1) for a, b in shapes) <= budget
    assert sum((r + 1) * (a + b + 1) for a, b in shapes) > budget
