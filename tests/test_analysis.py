"""Paired-seed aggregation and bootstrap intervals."""

from __future__ import annotations

import pytest

from curvalloc.analysis import bootstrap_ci, paired_deltas


def _runs():
    out = []
    for seed in range(4):
        out.append(
            {
                "rule": "uniform",
                "seed": seed,
                "budget_frac": 1.0,
                "final_metric": 0.50 + 0.02 * seed,
            }
        )
        out.append(
            {
                "rule": "twostage",
                "seed": seed,
                "budget_frac": 1.0,
                "final_metric": 0.53 + 0.02 * seed,
            }
        )
    return out


# Deltas are constant here even though the raw metrics vary by seed.
def test_pairing_removes_the_shared_seed_variance():
    comparisons = paired_deltas(_runs())[(1.0,)]
    (c,) = comparisons
    assert c.arm == "twostage" and c.n_pairs == 4
    assert c.mean == pytest.approx(0.03)
    assert c.std == pytest.approx(0.0, abs=1e-12)
    assert c.wins == 4


def test_unpaired_seeds_are_dropped():
    runs = _runs() + [{"rule": "twostage", "seed": 99, "budget_frac": 1.0, "final_metric": 10.0}]
    (c,) = paired_deltas(runs)[(1.0,)]
    assert c.n_pairs == 4
    assert c.mean == pytest.approx(0.03)


def test_groups_are_kept_separate():
    runs = _runs() + [
        {"rule": r, "seed": s, "budget_frac": 0.25, "final_metric": v}
        for r, v in (("uniform", 0.4), ("twostage", 0.3))
        for s in range(3)
    ]
    grouped = paired_deltas(runs)
    assert set(grouped) == {(1.0,), (0.25,)}
    assert grouped[(0.25,)][0].mean == pytest.approx(-0.1)
    assert grouped[(0.25,)][0].wins == 0


def test_missing_baseline_yields_no_comparison():
    runs = [
        {"rule": "twostage", "seed": s, "budget_frac": 1.0, "final_metric": 0.5} for s in range(3)
    ]
    assert paired_deltas(runs) == {}


def test_bootstrap_ci_brackets_the_mean():
    values = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08]
    lo, hi = bootstrap_ci(values, n_resamples=2000, seed=0)
    assert lo < sum(values) / len(values) < hi


def test_p1_gate_flags_a_redundant_second_order_signal():
    from curvalloc import CurvatureProfile, ModuleScore
    from curvalloc.analysis import p1_check

    def profile(ggn_scores):
        return CurvatureProfile(
            modules=[
                ModuleScore(
                    name=f"m{i}", n_params=4, shape=(2, 2), scores={"gradnorm": float(i), "ggn": g}
                )
                for i, g in enumerate(ggn_scores)
            ]
        )

    identical = p1_check(profile([0.0, 1.0, 2.0, 3.0, 4.0]))
    assert identical["spearman"] == pytest.approx(1.0)
    assert identical["killed"]

    partial = p1_check(profile([0.0, 2.0, 1.0, 4.0, 3.0]))
    assert not partial["killed"]
    assert partial["in_predicted_range"]
