"""Regression tests for the corrected DistilBERT protocol."""

from __future__ import annotations

import sys
from argparse import Namespace
from types import ModuleType

import pytest
from case_studies.cs2_distilbert import data, run, sweep


def test_run_defaults_share_head_and_data_but_use_rank_stable_lora():
    args = run.build_parser().parse_args([])
    assert args.head_seed == 0
    assert args.data_seed == 0
    assert args.profile_seed == 0
    assert args.permute_seed == 0
    assert args.lora_scaling == "rank_stable"
    assert "kfac_gain" in args.signals


def test_p3b_is_distinct_from_the_preserved_legacy_p3():
    legacy = sweep.EXPERIMENTS["P3"]
    corrected = sweep.EXPERIMENTS["P3b"]
    assert legacy["arms"][1][:2] == ("twostage", "newton")
    assert corrected["arms"][1][:2] == ("rankgain", "kfac_gain")
    assert "kfac_gain" not in legacy["signals"]
    assert "newton" not in corrected["signals"]


def test_p3b_sweep_plumbs_one_fixed_protocol_to_every_arm(monkeypatch, tmp_path):
    calls = []

    def fake_main(argv):
        calls.append(argv)
        rule = argv[argv.index("--alloc") + 1]
        seed = int(argv[argv.index("--seed") + 1])
        return {
            "run": f"fake-{rule}-{seed}",
            "rule": rule,
            "seed": seed,
            "budget_frac": 0.25,
            "final_metric": 0.0,
        }

    monkeypatch.setattr(sweep.cs2, "main", fake_main)
    monkeypatch.setattr(sweep.cs2, "RUNS", tmp_path)
    args = Namespace(
        experiment="P3b",
        seeds=1,
        seed_start=7,
        rank=8,
        steps=10,
        n_probes=2,
        device="cpu",
        probe_device="cpu",
        ft_lr=1e-3,
        lora_scaling="rank_stable",
        head_seed=3,
        data_seed=4,
        permute_seed=5,
        kfac_gain_damping_rel=0.02,
        newton_max_blocks=12,
        train_subset=64,
        eval_subset=None,
        max_length=16,
        batch_size=4,
        head_steps=2,
        probe_examples=16,
    )
    sweep.run_matrix(args)

    assert len(calls) == len(sweep.P3B_ARMS)
    for argv in calls:
        assert argv[argv.index("--head-seed") + 1] == "3"
        assert argv[argv.index("--seed") + 1] == "7"
        assert argv[argv.index("--data-seed") + 1] == "4"
        assert argv[argv.index("--permute-seed") + 1] == "5"
        assert argv[argv.index("--lora-scaling") + 1] == "rank_stable"
        assert "kfac_gain" in argv
        assert "newton" not in argv
        assert "--eval-subset" not in argv


def test_dataset_fallback_preserves_the_real_namespaced_error(monkeypatch):
    primary = PermissionError("cached dataset lock is not writable")
    calls = []

    def fail_load(name, task):
        calls.append((name, task))
        if name == "nyu-mll/glue":
            raise primary
        raise ValueError("obsolete bare alias")

    datasets = ModuleType("datasets")
    datasets.load_dataset = fail_load
    transformers = ModuleType("transformers")

    class AutoTokenizer:
        from_pretrained = staticmethod(lambda _name: object())

    transformers.AutoTokenizer = AutoTokenizer
    monkeypatch.setitem(sys.modules, "datasets", datasets)
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    with pytest.raises(PermissionError, match="lock is not writable"):
        data.load_glue("cola", train_subset=4, eval_subset=4)
    assert calls == [("nyu-mll/glue", "cola"), ("glue", "cola")]


@pytest.mark.parametrize(
    ("uniform", "permuted", "expected"),
    [
        (0.02, 0.02, "passes_both_clauses"),
        (0.02, 0.00, "fails_permutation_clause"),
        (0.00, 0.02, "fails_uniform_clause"),
        (0.00, 0.00, "fails_both_clauses"),
    ],
)
def test_p3b_status_is_computed_from_both_clauses(uniform, permuted, expected):
    comparisons = {
        "rankgain_vs_uniform": {"mean": uniform},
        "rankgain_vs_rankgain+permuted": {"mean": permuted},
    }
    assert sweep._p3b_status(comparisons, 0.015) == expected
