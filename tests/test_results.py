"""Consistency checks for the curated public result."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from curvalloc.analysis import bootstrap_ci

RESULT = Path(__file__).resolve().parents[1] / "results" / "cola_p3b.json"


@pytest.fixture(scope="module")
def result():
    return json.loads(RESULT.read_text())


@pytest.mark.parametrize(
    ("name", "arm", "baseline"),
    [
        ("rankgain_minus_uniform", "rankgain", "uniform"),
        ("rankgain_minus_permuted", "rankgain", "rankgain_permuted"),
        ("permuted_minus_uniform", "rankgain_permuted", "uniform"),
    ],
)
def test_comparisons_are_derived_from_paired_scores(result, name, arm, baseline):
    deltas = [a - b for a, b in zip(result["scores"][arm], result["scores"][baseline], strict=True)]
    comparison = result["comparisons"][name]
    assert comparison["n"] == len(deltas) == 8
    assert comparison["mean"] == pytest.approx(sum(deltas) / len(deltas))
    assert comparison["wins"] == sum(delta > 0 for delta in deltas)
    assert comparison["bootstrap_ci95"] == pytest.approx(bootstrap_ci(deltas))


def test_calibration_mean_is_derived_from_scores(result):
    scores = result["calibration"]["full_finetuning"]
    assert result["calibration"]["full_finetuning_mean"] == pytest.approx(sum(scores) / len(scores))
