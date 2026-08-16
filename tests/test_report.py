"""Self-contained report generation and summary statistics."""

from __future__ import annotations

import re

import pytest

from curvalloc.report import build_report, signal_agreement, z_scored_matrix

plotly = pytest.importorskip("plotly")

from tests.test_profile import ALL_SIGNALS  # noqa: E402


@pytest.fixture
def profile(mlp):
    import torch

    from curvalloc import default_lora_targets, profile_model

    model, task, batches = mlp
    return profile_model(
        model,
        task,
        batches,
        signals=("gradnorm", "ggn", "newton"),
        blocks=default_lora_targets(model),
        n_probes=4,
        dtype=torch.float64,
        newton_k=4,
    )


def test_z_scores_are_centred_per_signal(profile):
    rows = z_scored_matrix(profile, ["gradnorm", "ggn"])
    for row in rows:
        assert abs(sum(row) / len(row)) < 1e-9


def test_signal_agreement_is_a_correlation_matrix(profile):
    signals = ["gradnorm", "ggn", "newton"]
    rho = signal_agreement(profile, signals)
    for i, row in enumerate(rho):
        assert row[i] == pytest.approx(1.0)
        for j, v in enumerate(row):
            assert -1.0 - 1e-9 <= v <= 1.0 + 1e-9
            assert v == pytest.approx(rho[j][i])


def test_report_is_self_contained(profile, tmp_path):
    runs = [
        {
            "run": "a",
            "rule": "uniform",
            "signal": "ggn",
            "budget_frac": 1.0,
            "budget_used": 100,
            "final_accuracy": 0.5,
            "train_seconds": 12.0,
        },
        {
            "run": "b",
            "rule": "twostage",
            "signal": "newton",
            "budget_frac": 0.5,
            "budget_used": 50,
            "final_accuracy": 0.6,
            "train_seconds": 12.0,
        },
    ]
    verification = [{"name": "hvp_vs_dense", "value": 1e-14, "tolerance": 1e-10}]
    out = build_report(
        tmp_path / "r.html",
        profile=profile,
        runs=runs,
        verification=verification,
        stability={"ggn": [(4, 0.7), (16, 0.95)]},
    )
    html = out.read_text()
    assert html.startswith("<!doctype html>")
    assert "plotly" in html.lower()
    # No remote assets: the document must not load a script or stylesheet over the
    # network. Map-tile attributions and the logo link inside the inlined plotly
    # bundle are inert unless a map trace is actually drawn.)
    assert not re.search(
        r'<(script|link)\b[^>]*\b(src|href)\s*=\s*["\']https?://', html, flags=re.IGNORECASE
    )
    assert "PASS" in html
    assert html.count("<h2>") >= 4


def test_signal_list_is_in_sync():
    from curvalloc.profile import SIGNALS

    assert set(SIGNALS) == set(ALL_SIGNALS)
