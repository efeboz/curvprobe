"""Run fixed DistilBERT experiment matrices with paired seeds."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from case_studies.cs2_distilbert import run as cs2  # noqa: E402
from curvalloc.analysis import bootstrap_ci, paired_deltas  # noqa: E402
from curvalloc.report import build_report  # noqa: E402

DESCRIPTION = (
    "Case study 2 experiment matrix with the paired-seed protocol.\n"
    "\n"
    "python3 case_studies/cs2_distilbert/sweep.py --experiment P3b_core --seeds 8\n"
    "python3 case_studies/cs2_distilbert/sweep.py --experiment P3b_result"
)

# (allocator, signal, permutation control)
LEGACY_ARMS: tuple[tuple[str, str, bool], ...] = (
    ("uniform", "ggn", False),  # P3 baseline
    ("twostage", "newton", False),  # legacy P3 flagship
    ("twostage", "newton", True),  # P3 placement control
    ("prop", "gradnorm", False),  # first-order heuristic
    ("topmass", "ggn", False),
    ("layerselect", "newton", False),  # second consumer
    ("adalora", "newton", False),  # training-time adaptive baseline
)

P3B_CORE: tuple[tuple[str, str, bool], ...] = (
    ("uniform", "kfac_gain", False),
    ("rankgain", "kfac_gain", False),
    ("rankgain", "kfac_gain", True),
)
P3B_ARMS: tuple[tuple[str, str, bool], ...] = P3B_CORE + (
    ("prop", "gradnorm", False),
    ("topmass", "ggn", False),
    ("adalora", "kfac_gain", False),
)

EXPERIMENTS = {
    "P3": {
        "task": "cola",
        "fracs": (0.25,),
        "arms": LEGACY_ARMS,
        "signals": ("gradnorm", "ggn", "newton", "kfac"),
    },
    "P3b": {
        "task": "cola",
        "fracs": (0.25,),
        "arms": P3B_ARMS,
        "signals": ("gradnorm", "ggn", "kfac", "kfac_gain"),
    },
    "P3b_core": {
        "task": "cola",
        "fracs": (0.25,),
        "arms": P3B_CORE,
        "signals": ("gradnorm", "kfac", "kfac_gain"),
    },
    "P3b_control": {
        "task": "cola",
        "fracs": (0.25,),
        "arms": (P3B_CORE[2],),
        "signals": ("gradnorm", "kfac", "kfac_gain"),
    },
    "E3": {
        "task": "cola",
        "fracs": (1.0,),
        "arms": LEGACY_ARMS,
        "signals": ("gradnorm", "ggn", "newton", "kfac"),
    },
    "E4": {
        "task": "cola",
        "fracs": (1.0, 0.5, 0.25),
        "arms": LEGACY_ARMS,
        "signals": ("gradnorm", "ggn", "newton", "kfac"),
    },
    "E5": {
        "task": "sst2",
        "fracs": (1.0,),
        "arms": LEGACY_ARMS,
        "signals": ("gradnorm", "ggn", "newton", "kfac"),
    },
}


def run_matrix(args: argparse.Namespace) -> list[dict]:
    spec = EXPERIMENTS[args.experiment]
    results = []
    for frac in spec["fracs"]:
        for alloc, signal, permute in spec["arms"]:
            for seed in range(args.seed_start, args.seed_start + args.seeds):
                argv = [
                    "--task",
                    spec["task"],
                    "--alloc",
                    alloc,
                    "--signal",
                    signal,
                    "--run-tag",
                    args.experiment.lower(),
                    "--budget-frac",
                    str(frac),
                    "--seed",
                    str(seed),
                    "--rank",
                    str(args.rank),
                    "--steps",
                    str(args.steps),
                    "--n-probes",
                    str(args.n_probes),
                    "--device",
                    args.device,
                    "--probe-device",
                    args.probe_device,
                    "--ft-lr",
                    str(args.ft_lr),
                    "--lora-scaling",
                    args.lora_scaling,
                    "--head-seed",
                    str(args.head_seed),
                    "--data-seed",
                    str(args.data_seed),
                    "--permute-seed",
                    str(args.permute_seed),
                    "--kfac-gain-damping-rel",
                    str(args.kfac_gain_damping_rel),
                    "--signals",
                    *spec["signals"],
                ]
                if args.newton_max_blocks and "newton" in spec["signals"]:
                    argv += ["--newton-max-blocks", str(args.newton_max_blocks)]
                if permute:
                    argv.append("--permute-control")
                if args.train_subset:
                    argv += ["--train-subset", str(args.train_subset)]
                if args.eval_subset:
                    argv += ["--eval-subset", str(args.eval_subset)]
                argv += [
                    "--max-length",
                    str(args.max_length),
                    "--batch-size",
                    str(args.batch_size),
                    "--head-steps",
                    str(args.head_steps),
                    "--probe-examples",
                    str(args.probe_examples),
                ]
                result = cs2.main(argv)
                if result:
                    results.append(result)
                    print(f"  {result['run']}: {result['final_metric']:.4f}")

    out = cs2.RUNS / spec["task"] / f"{args.experiment}_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, sort_keys=True))
    _print_paired(results)
    return results


def _print_paired(results: list[dict]) -> None:
    print("\npaired deltas vs uniform (shared head; paired init, dropout and data order):")
    for (frac,), comparisons in paired_deltas(results, baseline="uniform").items():
        print(f"  budget x{frac}")
        for c in sorted(comparisons, key=lambda c: -c.mean):
            print(f"    {c.summary()}")


def cmd_report(args: argparse.Namespace) -> Path:
    task = EXPERIMENTS.get(args.experiment, {}).get("task", "cola")
    run_dir = cs2.RUNS / task
    runs = [
        json.loads(p.read_text())
        for p in sorted(run_dir.glob("*.json"))
        if not p.name.endswith("_summary.json")
    ]
    profiles = sorted((cs2.PROFILES).glob(f"{task}_*.json"))
    profile = None
    if profiles:
        from curvalloc import CurvatureProfile

        profile = CurvatureProfile.load(profiles[-1])
    if runs:
        _print_paired(runs)
    out = build_report(
        Path(args.out or f"reports/cs2_{task}.html"),
        profile=profile,
        runs=runs,
        title=f"curvalloc - cs2 DistilBERT / {task}",
        metric="final_metric",
    )
    print(f"wrote {out}")
    return out


def _comparison_payload(comparison) -> dict:
    return {
        "arm": comparison.arm,
        "baseline": comparison.baseline,
        "n": comparison.n_pairs,
        "deltas": comparison.deltas,
        "mean": comparison.mean,
        "sd": comparison.std,
        "sem": comparison.sem,
        "wins": comparison.wins,
        "bootstrap_ci95": bootstrap_ci(comparison.deltas),
    }


def _p3b_status(comparisons: dict[str, dict], threshold: float) -> str:
    passes_uniform = comparisons["rankgain_vs_uniform"]["mean"] >= threshold
    passes_permuted = comparisons["rankgain_vs_rankgain+permuted"]["mean"] >= threshold
    if passes_uniform and passes_permuted:
        return "passes_both_clauses"
    if passes_uniform:
        return "fails_permutation_clause"
    if passes_permuted:
        return "fails_uniform_clause"
    return "fails_both_clauses"


def cmd_p3b_result(_args: argparse.Namespace) -> Path:
    calibration_path = cs2.RUNS / "calibration_p3b.json"
    calibration = json.loads(calibration_path.read_text())
    noise = calibration["noise_floor"]
    runs = []
    for seed, score in noise["uniform"].items():
        runs.append(
            {"rule": "uniform", "seed": int(seed), "budget_frac": 0.25, "final_metric": score}
        )
    for seed, score in noise["arm"].items():
        runs.append(
            {"rule": "rankgain", "seed": int(seed), "budget_frac": 0.25, "final_metric": score}
        )
    controls = sorted((cs2.RUNS / "cola").glob("cola_p3b_control_*.json"))
    for path in controls:
        row = json.loads(path.read_text())
        runs.append(
            {
                "rule": "rankgain+permuted",
                "seed": row["seed"],
                "budget_frac": 0.25,
                "final_metric": row["final_metric"],
            }
        )

    versus_uniform = paired_deltas(runs, baseline="uniform")[(0.25,)]
    versus_permuted = paired_deltas(runs, baseline="rankgain+permuted")[(0.25,)]
    comparisons = {
        f"{c.arm}_vs_{c.baseline}": _comparison_payload(c)
        for c in [*versus_uniform, *versus_permuted]
        if {c.arm, c.baseline} <= {"uniform", "rankgain", "rankgain+permuted"}
    }
    threshold = 0.015
    payload = {
        "experiment": "P3b",
        "status": _p3b_status(comparisons, threshold),
        "threshold": threshold,
        "calibration": calibration,
        "comparisons": comparisons,
    }
    out = cs2.RUNS / "cola" / "P3b_result.json"
    out.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(json.dumps(comparisons, indent=2, sort_keys=True))
    print(f"wrote {out}")
    return out


def main(argv: list[str] | None = None):
    p = argparse.ArgumentParser(
        description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--experiment", choices=[*EXPERIMENTS, "P3b_result", "report"], default="E3")
    p.add_argument("--seeds", type=int, default=8, help="number of paired training seeds")
    p.add_argument(
        "--seed-start",
        type=int,
        default=0,
        help="use a disjoint range for final runs after calibration",
    )
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--steps", type=int, default=1600)
    # Calibrate against a full-fine-tuning ceiling before trusting this; a
    # mis-set adapter LR swamps any difference between allocation rules.
    p.add_argument("--ft-lr", type=float, default=1e-3)
    p.add_argument(
        "--newton-max-blocks",
        type=int,
        default=12,
        help="`newton` costs k GGN products per block; 36 blocks is ~85 min",
    )
    p.add_argument("--n-probes", type=int, default=16)
    p.add_argument("--train-subset", type=int, default=2048)
    p.add_argument("--eval-subset", type=int, default=None)
    p.add_argument("--max-length", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--head-steps", type=int, default=300)
    p.add_argument("--head-seed", type=int, default=0)
    p.add_argument("--data-seed", type=int, default=0)
    p.add_argument("--permute-seed", type=int, default=0)
    p.add_argument("--lora-scaling", choices=("constant", "rank_stable"), default="rank_stable")
    p.add_argument("--kfac-gain-damping-rel", type=float, default=1e-2)
    p.add_argument("--probe-examples", type=int, default=512)
    p.add_argument("--device", default="cpu")
    p.add_argument("--probe-device", default="cpu")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    if args.experiment == "report":
        return cmd_report(args)
    if args.experiment == "P3b_result":
        return cmd_p3b_result(args)
    return run_matrix(args)


if __name__ == "__main__":
    main()
