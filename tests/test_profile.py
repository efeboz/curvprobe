"""Profile determinism, completeness, provenance, and caching."""

from __future__ import annotations

import pytest
import torch

from curvalloc import CurvatureProfile, default_lora_targets, load_or_compute, profile_model
from curvalloc.profile import SIGNALS, probe_hash

ALL_SIGNALS = (
    "gradnorm",
    "fisher",
    "htrace",
    "hdiag",
    "ggn",
    "lanczos",
    "newton",
    "kfac",
    "kfac_gain",
)


@pytest.fixture
def profiled(mlp):
    model, task, batches = mlp
    return model, task, batches, default_lora_targets(model)


def test_every_declared_signal_runs(profiled):
    model, task, batches, blocks = profiled
    assert set(ALL_SIGNALS) == set(SIGNALS)
    profile = profile_model(
        model,
        task,
        batches,
        signals=ALL_SIGNALS,
        blocks=blocks,
        n_probes=4,
        dtype=torch.float64,
        lanczos_k=3,
        newton_k=4,
        fisher_max_examples=8,
    )
    assert len(profile) == len(blocks)
    for m in profile.modules:
        assert set(m.scores) == set(ALL_SIGNALS)
        assert m.top_eigs and len(m.top_eigs) == 3
        assert m.kfac_spectrum
        assert m.kfac_gain_spectrum
        assert len(m.kfac_gain_spectrum) <= min(m.shape)
        assert m.scores["kfac_gain"] == pytest.approx(sum(m.kfac_gain_spectrum))


# Every signal must build whatever operator it needs by itself.
#
# `fisher` and `gradnorm` want only a gradient, `kfac` wants no operator at all
# but each still needs a parameter template, so a single-signal profile is the
# case where a missing operator shows up.
@pytest.mark.parametrize("signal", ALL_SIGNALS)
def test_each_signal_runs_on_its_own(profiled, signal):
    model, task, batches, blocks = profiled
    profile = profile_model(
        model,
        task,
        batches,
        signals=(signal,),
        blocks=blocks,
        n_probes=2,
        dtype=torch.float64,
        lanczos_k=2,
        newton_k=3,
        fisher_max_examples=4,
    )
    assert set(profile.vector(signal)) == set(blocks)


def test_profile_is_deterministic(profiled):
    model, task, batches, blocks = profiled
    kwargs = dict(
        signals=("gradnorm", "htrace", "ggn"),
        blocks=blocks,
        n_probes=8,
        seed=3,
        dtype=torch.float64,
    )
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
    assert a.vector("htrace") != b.vector("htrace")  # Hutchinson


def test_probe_hash_detects_a_changed_probe_set(profiled):
    _, _, batches, _ = profiled
    other = [(b[0] + 1e-3, b[1]) for b in batches]
    assert probe_hash(batches) != probe_hash(other)
    assert probe_hash(batches) == probe_hash(list(batches))


def test_save_load_roundtrip(profiled, tmp_path):
    model, task, batches, blocks = profiled
    profile = profile_model(
        model,
        task,
        batches,
        signals=("ggn", "lanczos", "kfac_gain"),
        blocks=blocks,
        n_probes=4,
        dtype=torch.float64,
        lanczos_k=3,
    )
    loaded = CurvatureProfile.load(profile.save(tmp_path / "p.json"))
    assert loaded.names == profile.names
    assert loaded.meta["probe_hash"] == profile.meta["probe_hash"]
    for a, b in zip(profile.modules, loaded.modules, strict=True):
        assert a.scores == b.scores and a.shape == b.shape and a.top_eigs == b.top_eigs
        assert a.kfac_gain_spectrum == b.kfac_gain_spectrum


def test_load_or_compute_does_not_recompute(profiled, tmp_path):
    model, task, batches, blocks = profiled
    calls = []

    def compute():
        calls.append(1)
        return profile_model(
            model, task, batches, signals=("ggn",), blocks=blocks, n_probes=2, dtype=torch.float64
        )

    path = tmp_path / "cached.json"
    load_or_compute(path, compute)
    load_or_compute(path, compute)
    assert len(calls) == 1
    load_or_compute(path, compute, force=True)
    assert len(calls) == 2


def test_meta_records_what_produced_the_profile(profiled):
    model, task, batches, blocks = profiled
    profile = profile_model(
        model,
        task,
        batches,
        signals=("ggn",),
        blocks=blocks,
        n_probes=5,
        seed=2,
        dtype=torch.float64,
    )
    for key in (
        "seed",
        "n_probes",
        "signals",
        "mode",
        "probe_hash",
        "wall_clock_s",
        "matvecs",
        "torch",
    ):
        assert key in profile.meta
    assert profile.meta["matvecs"]["ggn"] == 5


def test_unknown_signal_is_rejected(profiled):
    model, task, batches, blocks = profiled
    with pytest.raises(ValueError, match="unknown signals"):
        profile_model(model, task, batches, signals=("not_a_signal",), blocks=blocks)


# `newton_max_blocks` is an approximate gradient shortlist.  The bound is still
# useful, but it must be reported rather than misrepresented as a proof that the
# shortlist preserved the winner.
def test_gain_shortlist_marks_unmeasured_blocks_and_reports_bounds(profiled):
    model, task, batches, blocks = profiled
    kw = dict(
        signals=("newton", "gradnorm"),
        blocks=blocks,
        dtype=torch.float64,
        newton_k=5,
        newton_damping=1e-2,
    )
    full = profile_model(model, task, batches, **kw)
    pruned = profile_model(model, task, batches, newton_max_blocks=2, **kw)

    gains = full.vector("newton")

    # The bound itself, checked directly against the measured gains.
    for name, g2 in full.vector("gradnorm").items():
        lam = full[name].extras["newton_lambda"]
        assert gains[name] <= g2 / (2 * lam) + 1e-9

    # Pruned-out blocks report a zero sentinel plus an explicit measured flag and
    # upper bound.  The profile metadata says that it is incomplete.
    zeroed = [m for m, v in pruned.vector("newton").items() if v == 0.0]
    assert len(zeroed) == len(blocks) - 2
    assert not pruned.meta["newton_complete"]
    for name in zeroed:
        assert pruned[name].extras["newton_measured"] == 0.0
        assert pruned[name].extras["newton_upper_bound"] > 0.0
    for name in set(blocks) - set(zeroed):
        assert pruned[name].extras["newton_measured"] == 1.0


def test_gradient_upper_bound_does_not_certify_the_newton_winner():
    # Same absolute damping for two PSD scalar blocks.  A has the larger
    # gradient bound and is shortlisted first, yet B has by far the larger true
    # Newton gain because A is stiff and B is soft.
    damping = 1.0
    g2_a, curvature_a = 4.0, 1000.0
    g2_b, curvature_b = 1.0, 0.0
    bound_a, bound_b = g2_a / (2 * damping), g2_b / (2 * damping)
    gain_a = 0.5 * g2_a / (curvature_a + damping)
    gain_b = 0.5 * g2_b / (curvature_b + damping)
    assert bound_a > bound_b
    assert gain_a < gain_b


def test_gain_shortlist_is_a_no_op_when_it_keeps_everything(profiled):
    model, task, batches, blocks = profiled
    kw = dict(signals=("newton",), blocks=blocks, dtype=torch.float64, newton_k=5)
    a = profile_model(model, task, batches, **kw)
    b = profile_model(model, task, batches, newton_max_blocks=len(blocks) + 5, **kw)
    assert a.vector("newton") == b.vector("newton")
    assert b.meta["newton_complete"]


# A cache key that omits the signal set silently returns a profile without the
# signal the caller asked for; the failure then surfaces much later as a KeyError
# inside an allocation rule. load_or_compute must notice and recompute.
def test_load_or_compute_recomputes_when_a_signal_is_missing(profiled, tmp_path):
    model, task, batches, blocks = profiled
    calls = []

    def compute(signals):
        def fn():
            calls.append(signals)
            return profile_model(
                model,
                task,
                batches,
                signals=signals,
                blocks=blocks,
                n_probes=2,
                dtype=torch.float64,
            )

        return fn

    path = tmp_path / "p.json"
    load_or_compute(path, compute(("ggn",)), require_signals=("ggn",))
    assert len(calls) == 1

    load_or_compute(path, compute(("ggn",)), require_signals=("ggn",))
    assert len(calls) == 1  # satisfied by the cache

    with pytest.warns(RuntimeWarning, match="lacks"):
        got = load_or_compute(
            path, compute(("ggn", "gradnorm")), require_signals=("ggn", "gradnorm")
        )
    assert len(calls) == 2
    assert set(got.signals()) >= {"ggn", "gradnorm"}


def test_load_or_compute_without_require_signals_is_unchanged(profiled, tmp_path):
    model, task, batches, blocks = profiled
    calls = []

    def compute():
        calls.append(1)
        return profile_model(
            model, task, batches, signals=("ggn",), blocks=blocks, n_probes=2, dtype=torch.float64
        )

    path = tmp_path / "q.json"
    load_or_compute(path, compute)
    load_or_compute(path, compute)
    assert len(calls) == 1


# Cached provenance must match every setting the profile depends on.
@pytest.mark.parametrize("key,stale", [("n_probes", 99), ("seed", 7), ("probe_hash", "deadbeef")])
def test_load_or_compute_recomputes_on_stale_metadata(profiled, tmp_path, key, stale):
    model, task, batches, blocks = profiled
    calls = []

    def compute():
        calls.append(1)
        return profile_model(
            model,
            task,
            batches,
            signals=("ggn",),
            blocks=blocks,
            n_probes=2,
            seed=0,
            dtype=torch.float64,
        )

    path = tmp_path / "p.json"
    good = {"n_probes": 2, "seed": 0}
    good["probe_hash"] = load_or_compute(path, compute, expect=good).meta["probe_hash"]
    assert len(calls) == 1

    load_or_compute(path, compute, expect=good)
    assert len(calls) == 1  # metadata matches, cache is used

    with pytest.warns(RuntimeWarning, match="stale"):
        load_or_compute(path, compute, expect={**good, key: stale})
    assert len(calls) == 2


def test_load_or_compute_reports_every_mismatch_at_once(profiled, tmp_path):
    model, task, batches, blocks = profiled

    def compute():
        return profile_model(
            model,
            task,
            batches,
            signals=("ggn",),
            blocks=blocks,
            n_probes=2,
            seed=0,
            dtype=torch.float64,
        )

    path = tmp_path / "p.json"
    load_or_compute(path, compute)
    with pytest.warns(RuntimeWarning, match="n_probes.*seed|seed.*n_probes"):
        load_or_compute(path, compute, expect={"n_probes": 99, "seed": 7})
