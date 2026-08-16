"""LoRA injection, initialization, scaling, and exact budgets."""

from __future__ import annotations

import copy

import pytest
import torch

from curvalloc import (
    AllocationPlan,
    CurvatureProfile,
    ModuleScore,
    allocate,
    count_trainable,
    default_lora_targets,
    inject_lora,
    merge_lora,
)
from curvalloc.lora import LoRALinear, apply_unfrozen
from curvalloc.models import TinyTransformer, TinyTransformerConfig
from curvalloc.verify import rel_error


@pytest.fixture
def model():
    torch.manual_seed(0)
    return TinyTransformer(
        TinyTransformerConfig(vocab_size=17, d_model=32, n_heads=2, n_layers=2, max_seq=8)
    )


# A synthetic profile over the real module set, so shapes and names are real.
def _profile_for(model: TinyTransformer) -> CurvatureProfile:
    blocks = default_lora_targets(model)
    params = dict(model.named_parameters())
    return CurvatureProfile(
        modules=[
            ModuleScore(
                name=name,
                n_params=params[names[0]].numel(),
                shape=tuple(params[names[0]].shape),
                scores={"ggn": 1.0 + i},
                kfac_spectrum=[1.0 / (1 + r) for r in range(32)],
            )
            for i, (name, names) in enumerate(blocks.items())
        ],
        meta={},
    )


def test_trainable_count_equals_budget_used(model):
    profile = _profile_for(model)
    plan = allocate(profile, budget=40_000, rule="topmass", signal="ggn", r_max=16)
    inject_lora(model, plan)
    assert count_trainable(model) == plan.budget_used


def test_adapted_model_is_the_identity_at_init(model):
    profile = _profile_for(model)
    plan = allocate(profile, budget=40_000, rule="prop", signal="ggn", r_max=16)
    reference = copy.deepcopy(model).eval()
    inject_lora(model, plan)
    x = torch.randint(0, 17, (3, 8))
    assert rel_error(model.eval()(x), reference(x)) == 0.0


def test_merge_reproduces_the_adapted_forward(model):
    profile = _profile_for(model)
    plan = allocate(profile, budget=40_000, rule="prop", signal="ggn", r_max=16)
    inject_lora(model, plan)
    for mod in model.modules():  # give B a non-zero value so the merge is non-trivial
        if isinstance(mod, LoRALinear):
            torch.nn.init.normal_(mod.lora_B, std=0.05)
    model.eval()
    x = torch.randint(0, 17, (3, 8))
    before = model(x)
    merged = merge_lora(model)
    assert rel_error(merged(x), before) < 1e-6
    assert not any(isinstance(m, LoRALinear) for m in merged.modules())


# Legacy constant mode keeps alpha/r fixed across heterogeneous ranks.
def test_constant_scaling_is_rank_independent(model):
    profile = _profile_for(model)
    plan = allocate(profile, budget=12_000, rule="prop", signal="ggn", r_max=32, log_scores=False)
    inject_lora(model, plan, alpha_ratio=2.0, scaling_mode="constant")
    scalings = {m.scaling for m in model.modules() if isinstance(m, LoRALinear)}
    ranks = {m.r for m in model.modules() if isinstance(m, LoRALinear)}
    assert scalings == {2.0}
    assert len(ranks) > 1, "test needs a heterogeneous plan to be meaningful"


def test_rank_stable_scaling_normalises_by_sqrt_rank(model):
    profile = _profile_for(model)
    plan = allocate(profile, budget=12_000, rule="prop", signal="ggn", r_max=32, log_scores=False)
    inject_lora(model, plan, alpha_ratio=2.0, scaling_mode="rank_stable")
    layers = [m for m in model.modules() if isinstance(m, LoRALinear)]
    assert len({m.r for m in layers}) > 1
    assert all(m.scaling * m.r**0.5 == pytest.approx(2.0) for m in layers)


def test_rank_stable_scaling_is_the_default(model):
    blocks = list(default_lora_targets(model))[:2]
    plan = AllocationPlan(
        ranks={blocks[0]: 2, blocks[1]: 8},
        budget=1,
        budget_used=1,
        rule="test",
        signal="test",
    )
    inject_lora(model, plan, alpha_ratio=2.0)
    layers = [m for m in model.modules() if isinstance(m, LoRALinear)]
    assert all(m.scaling * m.r**0.5 == pytest.approx(2.0) for m in layers)


def test_module_initialisation_is_nested_across_rank_allocations(model):
    profile = _profile_for(model)
    target = profile.names[3]
    zeros = {name: 0 for name in profile.names}
    small = AllocationPlan(
        ranks={**zeros, target: 2},
        budget=10_000,
        budget_used=0,
        rule="test",
        signal="test",
    )
    large = AllocationPlan(
        ranks={**zeros, target: 7},
        budget=10_000,
        budget_used=0,
        rule="test",
        signal="test",
    )
    a = inject_lora(copy.deepcopy(model), small, seed=11)
    b = inject_lora(copy.deepcopy(model), large, seed=11)
    assert torch.equal(
        dict(a.named_modules())[target].lora_A,
        dict(b.named_modules())[target].lora_A[:2],
    )


def test_module_initialisation_does_not_depend_on_other_active_modules(model):
    profile = _profile_for(model)
    first, target = profile.names[0], profile.names[3]
    base = {name: 0 for name in profile.names}
    alone = AllocationPlan(
        ranks={**base, target: 4},
        budget=10_000,
        budget_used=0,
        rule="test",
        signal="test",
    )
    with_earlier = AllocationPlan(
        ranks={**base, first: 5, target: 4},
        budget=10_000,
        budget_used=0,
        rule="test",
        signal="test",
    )
    a = inject_lora(copy.deepcopy(model), alone, seed=11)
    b = inject_lora(copy.deepcopy(model), with_earlier, seed=11)
    assert torch.equal(
        dict(a.named_modules())[target].lora_A,
        dict(b.named_modules())[target].lora_A,
    )


def test_rank_zero_modules_are_left_untouched(model):
    profile = _profile_for(model)
    plan = allocate(profile, budget=4_000, rule="topmass", signal="ggn", r_max=16)
    zero = [m for m, r in plan.ranks.items() if r == 0]
    assert zero, "test needs at least one dropped module"
    inject_lora(model, plan)
    named = dict(model.named_modules())
    assert all(not isinstance(named[m], LoRALinear) for m in zero)


def test_injection_is_seed_deterministic(model):
    profile = _profile_for(model)
    plan = allocate(profile, budget=40_000, rule="prop", signal="ggn", r_max=16)
    a = inject_lora(copy.deepcopy(model), plan, seed=7)
    b = inject_lora(copy.deepcopy(model), plan, seed=7)
    for (na, pa), (nb, pb) in zip(a.named_parameters(), b.named_parameters(), strict=True):
        assert na == nb and torch.equal(pa, pb)


def test_layerselect_unfreezes_exactly_the_chosen_modules(model):
    profile = _profile_for(model)
    plan = allocate(profile, budget=20_000, rule="layerselect", signal="ggn")
    apply_unfrozen(model, plan)
    assert count_trainable(model) == plan.budget_used
    named = dict(model.named_modules())
    for name in plan.unfrozen:
        assert all(p.requires_grad for p in named[name].parameters())
