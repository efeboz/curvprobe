"""Allocation invariants and matched-budget controls."""

from __future__ import annotations

import random

import pytest
from scipy import stats as scipy_stats

from curvalloc import CurvatureProfile, ModuleScore, allocate, permute_ranks, spearman
from curvalloc.allocate import RULES, plan_cost, uniform_budget, uniform_rank_cap


# Synthetic profile with heavy-tailed scores and two distinct module shapes.
def make_profile(n_modules: int = 12, seed: int = 0) -> CurvatureProfile:
    rng = random.Random(seed)
    modules = []
    for i in range(n_modules):
        shape = (64, 64) if i % 3 else (128, 64)  # two cost classes, as in a transformer
        score = 10 ** rng.uniform(-4, 1)
        modules.append(
            ModuleScore(
                name=f"blocks.{i // 4}.m{i % 4}",
                n_params=shape[0] * shape[1],
                shape=shape,
                scores={
                    "ggn": score,
                    "newton": score * rng.uniform(0.1, 10),
                    "kfac_gain": score,
                },
                kfac_spectrum=[score / (1 + r) ** 1.5 for r in range(64)],
                kfac_gain_spectrum=[score / (1 + r) ** 1.5 for r in range(64)],
            )
        )
    return CurvatureProfile(modules=modules, meta={"seed": seed})


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("frac", [1.0, 0.5, 0.25])
def test_budget_is_never_exceeded(rule, frac):
    profile = make_profile()
    budget = int(uniform_budget(profile, 8) * frac)
    signal = "newton" if rule == "twostage" else "kfac_gain" if rule == "rankgain" else "ggn"
    plan = allocate(profile, budget=budget, rule=rule, signal=signal, r_max=32)
    assert plan.budget_used <= budget
    if rule != "layerselect":
        assert plan_cost(profile, plan.ranks) == plan.budget_used


# Leaving budget on the table would hand a rule an unfair handicap.
#
# The slack bound is the cheapest single rank increment: below that, no further
# rank fits anywhere.
@pytest.mark.parametrize("rule", ["uniform", "prop", "topmass", "twostage", "rankgain"])
def test_budget_is_nearly_saturated(rule):
    profile = make_profile()
    budget = uniform_budget(profile, 8)
    signal = "newton" if rule == "twostage" else "kfac_gain" if rule == "rankgain" else "ggn"
    plan = allocate(profile, budget=budget, rule=rule, signal=signal, r_max=32)
    cheapest = min(m.lora_cost_per_rank() for m in profile.modules)
    assert budget - plan.budget_used < cheapest


def test_uniform_is_uniform():
    profile = make_profile()
    plan = allocate(profile, budget=uniform_budget(profile, 8), rule="uniform", r_max=32)
    assert set(plan.ranks.values()) == {8}


def test_rank_cap_tracks_uniform_rank_at_the_evaluated_budget():
    profile = make_profile()
    full = uniform_budget(profile, 8)
    assert uniform_rank_cap(profile, full) == 32
    assert uniform_rank_cap(profile, full // 4) == 8


def test_rank_bounds_are_respected():
    profile = make_profile()
    plan = allocate(profile, budget=uniform_budget(profile, 8), rule="prop", r_min=2, r_max=10)
    assert min(plan.ranks.values()) >= 2
    assert max(plan.ranks.values()) <= 10


def test_prop_orders_ranks_by_score():
    profile = make_profile()
    plan = allocate(
        profile,
        budget=uniform_budget(profile, 8),
        rule="prop",
        signal="ggn",
        r_max=64,
        log_scores=False,
    )
    top = max(profile.modules, key=lambda m: m.scores["ggn"]).name
    bottom = min(profile.modules, key=lambda m: m.scores["ggn"]).name
    assert plan.ranks[top] > plan.ranks[bottom]


# The log transform is what stops one outlier module from eating the budget.
def test_log_scores_compress_the_allocation():
    profile = make_profile()
    budget = uniform_budget(profile, 8)
    raw = allocate(profile, budget=budget, rule="prop", log_scores=False, r_max=64)
    log = allocate(profile, budget=budget, rule="prop", log_scores=True, r_max=64)
    assert max(log.ranks.values()) < max(raw.ranks.values())
    assert sum(r > 0 for r in log.ranks.values()) >= sum(r > 0 for r in raw.ranks.values())


def test_permutation_control_preserves_budget_and_multiset():
    profile = make_profile()
    plan = allocate(profile, budget=uniform_budget(profile, 8), rule="topmass", r_max=32)
    shuffled = permute_ranks(plan, profile, seed=3)
    assert shuffled.budget_used == plan.budget_used
    assert sorted(shuffled.ranks.values()) == sorted(plan.ranks.values())
    assert shuffled.meta["permuted_fraction"] == 1.0


def test_allocation_is_deterministic():
    profile = make_profile()
    kwargs = dict(budget=uniform_budget(profile, 8), rule="twostage", signal="newton", r_max=32)
    assert allocate(profile, **kwargs).ranks == allocate(profile, **kwargs).ranks


def test_rankgain_spends_on_largest_marginal_gain_per_parameter():
    modules = [
        ModuleScore(
            name="cheap",
            n_params=16,
            shape=(4, 4),
            scores={"kfac_gain": 10.0},
            kfac_gain_spectrum=[4.0, 1.0],
        ),
        ModuleScore(
            name="expensive",
            n_params=48,
            shape=(8, 4),
            scores={"kfac_gain": 10.0},
            kfac_gain_spectrum=[5.0, 4.0],
        ),
    ]
    profile = CurvatureProfile(modules)
    plan = allocate(profile, budget=20, rule="rankgain", signal="kfac_gain", r_max=2)
    # Values per parameter: cheap ranks 4/8, 1/8; expensive ranks 5/12, 4/12.
    # The first cheap rank and first expensive rank exactly fill the budget.
    assert plan.ranks == {"cheap": 1, "expensive": 1}


def test_rankgain_requires_rank_gain_spectra():
    profile = make_profile()
    profile.modules[0].kfac_gain_spectrum = None
    with pytest.raises(ValueError, match="requires a profile"):
        allocate(profile, budget=uniform_budget(profile, 2), rule="rankgain")


def test_twostage_rejects_an_incomplete_newton_profile():
    profile = make_profile()
    profile.meta["newton_complete"] = False
    with pytest.raises(ValueError, match="incomplete Newton shortlist"):
        allocate(
            profile,
            budget=uniform_budget(profile, 2),
            rule="twostage",
            signal="newton",
        )


def test_layerselect_fits_whole_modules():
    profile = make_profile()
    budget = uniform_budget(profile, 8)
    plan = allocate(profile, budget=budget, rule="layerselect", signal="ggn")
    assert plan.budget_used == sum(profile[m].n_params for m in plan.unfrozen)
    assert plan.budget_used <= budget


def test_plan_roundtrips_through_json(tmp_path):
    profile = make_profile()
    plan = allocate(profile, budget=uniform_budget(profile, 4), rule="prop")
    from curvalloc.allocate import AllocationPlan

    assert AllocationPlan.load(plan.save(tmp_path / "plan.json")).ranks == plan.ranks


def test_spearman_matches_scipy():
    rng = random.Random(0)
    a = [rng.random() for _ in range(50)]
    b = [rng.random() for _ in range(50)]
    assert spearman(a, b) == pytest.approx(scipy_stats.spearmanr(a, b).statistic, abs=1e-12)
    assert spearman(a, a) == pytest.approx(1.0)


def test_spearman_handles_ties():
    a = [1.0, 1.0, 2.0, 3.0]
    b = [2.0, 2.0, 1.0, 4.0]
    assert spearman(a, b) == pytest.approx(scipy_stats.spearmanr(a, b).statistic, abs=1e-12)


# A degenerate but legal bound: r_min == r_max == 0 must not raise.
@pytest.mark.parametrize("rule", ["prop", "topmass", "twostage", "rankgain"])
def test_r_max_zero_allocates_nothing(rule):
    profile = make_profile()
    signal = "newton" if rule == "twostage" else "kfac_gain" if rule == "rankgain" else "ggn"
    plan = allocate(profile, budget=10_000, rule=rule, signal=signal, r_min=0, r_max=0)
    assert plan.budget_used == 0
    assert set(plan.ranks.values()) == {0}


def test_zero_budget_is_handled():
    profile = make_profile()
    for rule in RULES:
        plan = allocate(
            profile,
            budget=0,
            rule=rule,
            signal=(
                "newton" if rule == "twostage" else "kfac_gain" if rule == "rankgain" else "ggn"
            ),
        )
        assert plan.budget_used == 0
