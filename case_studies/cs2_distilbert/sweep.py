"""Case study 2 experiment matrix with the paired-seed protocol.

E3  CoLA at budget B, all arms, >= 8 paired seeds  -- the headline result.
E4  CoLA at B, B/2, B/4                            -- graceful degradation (P3 is at B/4).
E5  SST-2 subset                                   -- sanity only; it saturates.

The arm list is fixed here rather than passed on the command line so that the
comparison set cannot drift between runs.

    python case_studies/cs2_distilbert/sweep.py --experiment E3 --seeds 8
    python case_studies/cs2_distilbert/sweep.py --experiment report
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from case_studies.cs2_distilbert import run as cs2  # noqa: E402
from curvalloc.analysis import paired_deltas  # noqa: E402
from curvalloc.report import build_report  # noqa: E402

#: (alloc, signal, permutation-control)
ARMS: tuple[tuple[str, str, bool], ...] = (
    ("uniform", "ggn", False),
    ("prop", "gradnorm", False),      # first-order heuristic
    ("topmass", "ggn", False),
    ("twostage", "newton", False),    # flagship
    ("twostage", "newton", True),     # placement control
    ("layerselect", "newton", False),  # second consumer
    ("adalora", "newton", False),     # training-time adaptive baseline
)

EXPERIMENTS = {
    "E3": {"task": "cola", "fracs": (1.0,)},
    "E4": {"task": "cola", "fracs": (1.0, 0.5, 0.25)},
    "E5": {"task": "sst2", "fracs": (1.0,)},
}


def run_matrix(args: argparse.Namespace) -> list[dict]:
    spec = EXPERIMENTS[args.experiment]
    results = []
    for frac in spec["fracs"]:
        for alloc, signal, permute in ARMS:
            for seed in range(args.seeds):
                argv = [
                    "--task", spec["task"], "--alloc", alloc, "--signal", signal,
                    "--budget-frac", str(frac), "--seed", str(seed),
                    "--rank", str(args.rank), "--steps", str(args.steps),
                    "--n-probes", str(args.n_probes), "--device", args.device,
                    "--probe-device", args.probe_device,
                ]
                if permute:
                    argv.append("--permute-control")
                if args.train_subset:
                    argv += ["--train-subset", str(args.train_subset)]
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
    print("\npaired deltas vs uniform (same seed = same init and data order):")
    for (frac,), comparisons in paired_deltas(results, baseline="uniform").items():
        print(f"  budget x{frac}")
        for c in sorted(comparisons, key=lambda c: -c.mean):
            print(f"    {c.summary()}")


def cmd_report(args: argparse.Namespace) -> Path:
    task = EXPERIMENTS.get(args.experiment, {}).get("task", "cola")
    run_dir = cs2.RUNS / task
    runs = [
        json.loads(p.read_text()) for p in sorted(run_dir.glob("*.json"))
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
        profile=profile, runs=runs, title=f"curvalloc - cs2 DistilBERT / {task}",
        metric="final_metric",
    )
    print(f"wrote {out}")
    return out


def main(argv: list[str] | None = None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", choices=[*EXPERIMENTS, "report"], default="E3")
    p.add_argument("--seeds", type=int, default=8, help=">= 8 paired seeds, per the plan")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--steps", type=int, default=1600)
    p.add_argument("--n-probes", type=int, default=16)
    p.add_argument("--train-subset", type=int, default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--probe-device", default="cpu")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    return cmd_report(args) if args.experiment == "report" else run_matrix(args)


if __name__ == "__main__":
    main()
