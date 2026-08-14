"""LoRA injection: the plan's budget must be the model's trainable count, exactly."""

from __future__ import annotations

import copy

import pytest
import torch

from curvalloc import (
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


def _profile_for(model: TinyTransformer) -> CurvatureProfile:
    """A synthetic profile over the real module set, so shapes and names are real."""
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


def test_scaling_is_rank_independent(model):
    """alpha = alpha_ratio * r keeps alpha/r constant across heterogeneous ranks.

    Without this, a rank-16 module would be scaled 4x weaker than a rank-4 one and
    every heterogeneous allocation would be confounded by the scaling alone.
    """
    profile = _profile_for(model)
    plan = allocate(profile, budget=12_000, rule="prop", signal="ggn", r_max=32,
                    log_scores=False)
    inject_lora(model, plan, alpha_ratio=2.0)
    scalings = {m.scaling for m in model.modules() if isinstance(m, LoRALinear)}
    ranks = {m.r for m in model.modules() if isinstance(m, LoRALinear)}
    assert scalings == {2.0}
    assert len(ranks) > 1, "test needs a heterogeneous plan to be meaningful"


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
