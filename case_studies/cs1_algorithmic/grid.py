"""Algorithmic experiment matrix and estimator-variance study."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from case_studies.cs1_algorithmic import train as cs1  # noqa: E402
from case_studies.cs1_algorithmic.tasks import build_task, make_probe_task  # noqa: E402
from curvalloc import default_lora_targets, profile_model, spearman  # noqa: E402
from curvalloc.models import TinyTransformer, TinyTransformerConfig  # noqa: E402
from curvalloc.report import build_report  # noqa: E402

DESCRIPTION = (
    "Case study 1 experiment matrix (E1, E2) and the estimator-variance study.\n"
    "\n"
    "python3 case_studies/cs1_algorithmic/grid.py runs --seeds 3\n"
    "python3 case_studies/cs1_algorithmic/grid.py variance\n"
    "python3 case_studies/cs1_algorithmic/grid.py report"
)

ARMS: tuple[tuple[str, str, bool], ...] = (
    ("uniform", "ggn", False),
    ("prop", "gradnorm", False),  # first-order heuristic baseline
    ("prop", "ggn", False),
    ("topmass", "ggn", False),
    ("twostage", "newton", False),
    ("rankgain", "kfac_gain", False),
    ("random", "ggn", False),
    ("twostage", "newton", True),  # placement control: same ranks, shuffled
    ("rankgain", "kfac_gain", True),
)
FRACTIONS = (1.0, 0.5, 0.25)


def _common_args(args: argparse.Namespace, extra: list[str]) -> list[str]:
    return [
        "--source",
        args.source,
        "--target",
        args.target,
        "--d-model",
        str(args.d_model),
        "--n-layers",
        str(args.n_layers),
        "--pretrain-steps",
        str(args.pretrain_steps),
        "--steps",
        str(args.steps),
        "--rank",
        str(args.rank),
        "--ft-lr",
        str(args.ft_lr),
        "--lora-scaling",
        args.lora_scaling,
        "--permute-seed",
        str(args.permute_seed),
        "--n-probes",
        str(args.n_probes),
        "--probe-examples",
        str(args.probe_examples),
        *extra,
        "--signals",
        *args.signals,  # nargs="+": must come last or it eats later flags
    ]


def cmd_runs(args: argparse.Namespace) -> list[dict]:
    results = []
    for rule, signal, permute in ARMS:
        for frac in FRACTIONS:
            for seed in range(args.seeds):
                extra = [
                    "--alloc",
                    rule,
                    "--signal",
                    signal,
                    "--budget-frac",
                    str(frac),
                    "--seed",
                    str(seed),
                ]
                if permute:
                    extra.append("--permute-control")
                result = cs1.main(_common_args(args, extra))
                if result:
                    results.append(result)
                    print(f"  {result['run']}: {result['final_accuracy']:.4f}")
    out = cs1.RUNS / args.target / "grid_summary.json"
    out.write_text(json.dumps(results, indent=2, sort_keys=True))
    print(f"wrote {out} ({len(results)} runs)")
    return results


# Ranking stability vs. probe count, against an n=`reference` profile.
#
# Repeated at several seeds per probe count: a single draw would confound
# estimator variance with the luck of one probe set.
def cmd_variance(args: argparse.Namespace) -> dict[str, list[tuple[int, float]]]:
    base = cs1.build_parser().parse_args(_common_args(args, []))
    ckpt = cs1.pretrain(base)
    task = build_task(args.target)
    payload = torch.load(ckpt, weights_only=False)
    model = TinyTransformer(TinyTransformerConfig(**payload["config"]))
    model.load_state_dict(payload["state_dict"])
    model.eval()

    gen = torch.Generator().manual_seed(20_000)
    n_batches = max(1, args.probe_examples // 256)
    batches = [task.sample(256, gen) for _ in range(n_batches)]
    probe = make_probe_task(task)
    blocks = default_lora_targets(model)
    signals = tuple(s for s in ("htrace", "ggn") if s in args.signals)

    def run(n_probes: int, seed: int):
        return profile_model(
            model, probe, batches, signals=signals, blocks=blocks, n_probes=n_probes, seed=seed
        )

    reference = run(args.reference, 999)
    stability: dict[str, list[tuple[int, float]]] = {s: [] for s in signals}
    for n in args.probe_counts:
        for signal in signals:
            rhos = [
                spearman(
                    list(run(n, seed).vector(signal).values()),
                    list(reference.vector(signal).values()),
                )
                for seed in range(args.variance_seeds)
            ]
            stability[signal].append((n, sum(rhos) / len(rhos)))
            print(f"  n_probes={n:3d} {signal:8s} rho={stability[signal][-1][1]:.3f}")

    out = cs1.RUNS / args.target / "variance.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stability, indent=2, sort_keys=True))
    print(f"wrote {out}")
    return stability


def cmd_report(args: argparse.Namespace) -> Path:
    base = cs1.build_parser().parse_args(_common_args(args, []))
    ckpt = cs1.pretrain(base)
    profile = cs1.build_profile(base, ckpt)

    run_dir = cs1.RUNS / args.target
    runs = [
        json.loads(p.read_text())
        for p in sorted(run_dir.glob("*.json"))
        if p.name not in ("grid_summary.json", "variance.json")
    ]
    stability_path = run_dir / "variance.json"
    stability = json.loads(stability_path.read_text()) if stability_path.exists() else None

    verification = _verification_records()
    out = build_report(
        Path(args.out or f"reports/cs1_{args.target}.html"),
        profile=profile,
        runs=runs,
        verification=verification,
        stability=stability,
        title=f"curvalloc - cs1 {args.source} -> {args.target}",
    )
    print(f"wrote {out}")
    return out


# Re-run the cheap rungs on a 3k-parameter MLP so the report carries live numbers.
def _verification_records() -> list[dict]:
    from torch import nn

    from curvalloc import HVPOperator, ProbeTask
    from curvalloc.verify import verify_operator

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(6, 10), nn.Tanh(), nn.Linear(10, 3)).double()
    task = ProbeTask(
        outputs=lambda m, b: m(b[0]), criterion=lambda o, b: nn.functional.cross_entropy(o, b[1])
    )
    batches = [(torch.randn(8, 6, dtype=torch.float64), torch.randint(0, 3, (8,)))]
    op = HVPOperator(model, task, batches, param_names=["0.weight"], dtype=torch.float64)
    return [
        {"name": r.name, "value": r.value, "tolerance": r.tolerance}
        for r in verify_operator(op, ["0.weight"])
    ]


def main(argv: list[str] | None = None):
    p = argparse.ArgumentParser(
        description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("command", choices=["runs", "variance", "report"])
    p.add_argument("--source", default="mod97_add")
    p.add_argument("--target", default="mod97_mul")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--pretrain-steps", type=int, default=4000)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument(
        "--ft-lr",
        type=float,
        default=1e-3,
        help="calibrate against a full-fine-tuning ceiling before comparison",
    )
    p.add_argument("--n-probes", type=int, default=16)
    p.add_argument("--probe-examples", type=int, default=1024)
    p.add_argument(
        "--signals", nargs="+", default=["gradnorm", "htrace", "ggn", "newton", "kfac", "kfac_gain"]
    )
    p.add_argument("--lora-scaling", choices=("constant", "rank_stable"), default="rank_stable")
    p.add_argument("--permute-seed", type=int, default=0)
    p.add_argument("--probe-counts", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    p.add_argument("--reference", type=int, default=128)
    p.add_argument("--variance-seeds", type=int, default=3)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    return {"runs": cmd_runs, "variance": cmd_variance, "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    main()
