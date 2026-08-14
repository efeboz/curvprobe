"""Profiling contract: deterministic, cacheable, and honest about what produced it.

Experiments compare methods against profiles computed once and reused; if
profiling were not a pure function of ``(seed, probe set, settings)`` the whole
comparison would drift underneath them.
"""

from __future__ import annotations

import pytest
import torch

from curvalloc import CurvatureProfile, default_lora_targets, load_or_compute, profile_model
from curvalloc.profile import SIGNALS, probe_hash

ALL_SIGNALS = ("gradnorm", "fisher", "htrace", "hdiag", "ggn", "lanczos", "newton", "kfac")


@pytest.fixture
def profiled(mlp):
    model, task, batches = mlp
    return model, task, batches, default_lora_targets(model)


def test_every_declared_signal_runs(profiled):
    model, task, batches, blocks = profiled
    assert set(ALL_SIGNALS) == set(SIGNALS)
    profile = profile_model(model, task, batches, signals=ALL_SIGNALS, blocks=blocks,
                            n_probes=4, dtype=torch.float64, lanczos_k=3, newton_k=4,
                            fisher_max_examples=8)
    assert len(profile) == len(blocks)
    for m in profile.modules:
        assert set(m.scores) == set(ALL_SIGNALS)
        assert m.top_eigs and len(m.top_eigs) == 3
        assert m.kfac_spectrum


@pytest.mark.parametrize("signal", ALL_SIGNALS)
def test_each_signal_runs_on_its_own(profiled, signal):
    """Every signal must build whatever operator it needs by itself.

    `fisher` and `gradnorm` want only a gradient, `kfac` wants no operator at all
    -- but each still needs a parameter template, so a single-signal profile is
    the case where a missing operator shows up.
    """
    model, task, batches, blocks = profiled
    profile = profile_model(model, task, batches, signals=(signal,), blocks=blocks,
                            n_probes=2, dtype=torch.float64, lanczos_k=2, newton_k=3,
                            fisher_max_examples=4)
    assert set(profile.vector(signal)) == set(blocks)


def test_profile_is_deterministic(profiled):
    model, task, batches, blocks = profiled
    kwargs = dict(signals=("gradnorm", "htrace", "ggn"), blocks=blocks, n_probes=8,
                  seed=3, dtype=torch.float64)
    a = profile_model(model, task, batches, **kwargs)
    b = profile_model(model, task, batches, **kwargs)
    for ma, mb in zip(a.modules, b.modules, strict=True):
        assert ma.scores == mb.scores
    assert a.meta["probe_hash"] == b.meta["probe_hash"]


def test_different_seeds_move_only_the_stochastic_signals(profiled):
    model, task, batches, blocks = profiled
    kw = dict(signals=("gradnorm", "htrace"), blocks=blocks, n_probes=4, dtype=torch.float64)
    a = profile_model(model, task, batches, seed=0, **kw)
    b = profile_model(model, task, batches, seed=1, **kw)
    assert a.vector("gradnorm") == b.vector("gradnorm")  # exact, one backward pass
    assert a.vector("htrace") != b.vector("htrace")      # Hutchinson


def test_probe_hash_detects_a_changed_probe_set(profiled):
    _, _, batches, _ = profiled
    other = [(b[0] + 1e-3, b[1]) for b in batches]
    assert probe_hash(batches) != probe_hash(other)
    assert probe_hash(batches) == probe_hash(list(batches))


def test_save_load_roundtrip(profiled, tmp_path):
    model, task, batches, blocks = profiled
    profile = profile_model(model, task, batches, signals=("ggn", "lanczos"), blocks=blocks,
                            n_probes=4, dtype=torch.float64, lanczos_k=3)
    loaded = CurvatureProfile.load(profile.save(tmp_path / "p.json"))
    assert loaded.names == profile.names
    assert loaded.meta["probe_hash"] == profile.meta["probe_hash"]
    for a, b in zip(profile.modules, loaded.modules, strict=True):
        assert a.scores == b.scores and a.shape == b.shape and a.top_eigs == b.top_eigs


def test_load_or_compute_does_not_recompute(profiled, tmp_path):
    model, task, batches, blocks = profiled
    calls = []

    def compute():
        calls.append(1)
        return profile_model(model, task, batches, signals=("ggn",), blocks=blocks, n_probes=2,
                             dtype=torch.float64)

    path = tmp_path / "cached.json"
    load_or_compute(path, compute)
    load_or_compute(path, compute)
    assert len(calls) == 1
    load_or_compute(path, compute, force=True)
    assert len(calls) == 2


def test_meta_records_what_produced_the_profile(profiled):
    model, task, batches, blocks = profiled
    profile = profile_model(model, task, batches, signals=("ggn",), blocks=blocks,
                            n_probes=5, seed=2, dtype=torch.float64)
    for key in ("seed", "n_probes", "signals", "mode", "probe_hash", "wall_clock_s",
                "matvecs", "torch"):
        assert key in profile.meta
    assert profile.meta["matvecs"]["ggn"] == 5


def test_unknown_signal_is_rejected(profiled):
    model, task, batches, blocks = profiled
    with pytest.raises(ValueError, match="unknown signals"):
        profile_model(model, task, batches, signals=("not_a_signal",), blocks=blocks)
