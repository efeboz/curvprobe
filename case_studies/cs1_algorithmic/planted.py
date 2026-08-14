"""Planted-sensitivity benchmark -- the pipeline's pass/fail gate (prediction P2).

Ground truth by construction: take a converged model, damage *exactly one*
module, and ask the profiler to find it. The recovery budget is far too small to
retrain everything, so an allocation that misroutes cannot be rescued by
optimisation.

    profiler passes iff  argmax_m score_m == the corrupted module
    allocator passes iff twostage routes >= 60% of the budget to it

Caveat, stated up front: corrupting a module manufactures a large local gradient
there, so ``gradnorm`` will usually find it too. This benchmark validates the
*pipeline*, not the superiority of second-order signals -- that question belongs
to P1 (signal disagreement on DistilBERT) and P3 (matched-budget quality).

    python case_studies/cs1_algorithmic/planted.py --variant noise --trials 20
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from case_studies.cs1_algorithmic import train as cs1  # noqa: E402
from case_studies.cs1_algorithmic.tasks import build_task, make_probe_task  # noqa: E402
from curvalloc import (  # noqa: E402
    allocate,
    default_lora_targets,
    profile_model,
    uniform_budget,
)
from curvalloc.models import TinyTransformer, TinyTransformerConfig  # noqa: E402

CORRUPTIONS = ("noise", "permute_rows", "scale")


@dataclass
class TrialResult:
    trial: int
    variant: str
    target: str
    top1: dict[str, str]           # signal -> top-scoring module
    target_rank: dict[str, int]    # signal -> 1-based rank of the target module
    budget_fraction: dict[str, float]  # rule -> share of budget routed to target
    accuracy_before: float
    accuracy_after: float


def corrupt_module(
    model: torch.nn.Module, name: str, kind: str, scale: float, generator: torch.Generator
) -> None:
    """Damage one weight matrix in place.

    ``noise``        add N(0, (scale · RMS(W))²) -- a smooth, calibrated perturbation.
    ``permute_rows`` shuffle output rows -- structure-destroying, norm-preserving.
    ``scale``        multiply by ``scale`` -- changes magnitude, not direction.
    """
    weight = dict(model.named_modules())[name].weight
    with torch.no_grad():
        if kind == "noise":
            sigma = scale * weight.pow(2).mean().sqrt()
            weight.add_(torch.randn(weight.shape, generator=generator) * sigma)
        elif kind == "permute_rows":
            weight.copy_(weight[torch.randperm(weight.shape[0], generator=generator)])
        elif kind == "scale":
            weight.mul_(scale)
        else:
            raise ValueError(f"unknown corruption {kind!r}")


def _load(ckpt: Path) -> TinyTransformer:
    payload = torch.load(ckpt, weights_only=False)
    model = TinyTransformer(TinyTransformerConfig(**payload["config"]))
    model.load_state_dict(payload["state_dict"])
    return model.eval()


def run_trial(args: argparse.Namespace, base_args: argparse.Namespace, ckpt: Path,
              trial: int, target: str) -> TrialResult:
    task = build_task(args.task)
    gen = torch.Generator().manual_seed(40_000 + trial)

    model = _load(ckpt)
    eval_batch = task.sample(1024, torch.Generator().manual_seed(30_000))
    acc_before = task.metrics(model, eval_batch)["accuracy"]
    corrupt_module(model, target, args.variant, args.scale, gen)
    acc_after = task.metrics(model, eval_batch)["accuracy"]

    probe_gen = torch.Generator().manual_seed(20_000 + trial)
    n_batches = max(1, args.probe_examples // args.probe_batch)
    batches = [task.sample(args.probe_batch, probe_gen) for _ in range(n_batches)]

    profile = profile_model(
        model,
        make_probe_task(task),
        batches,
        signals=tuple(args.signals),
        blocks=default_lora_targets(model),
        n_probes=args.n_probes,
        seed=trial,
        isolate=args.isolate,
    )

    top1, target_rank = {}, {}
    for signal in args.signals:
        order = sorted(profile.modules, key=lambda m: (-m.scores[signal], m.name))
        top1[signal] = order[0].name
        target_rank[signal] = [m.name for m in order].index(target) + 1

    budget = uniform_budget(profile, base_args.rank)
    budget_fraction = {}
    for rule, signal in (("twostage", "newton"), ("topmass", "ggn"), ("prop", "ggn")):
        if signal not in args.signals:
            continue
        plan = allocate(profile, budget=budget, rule=rule, signal=signal,
                        r_max=4 * base_args.rank)
        cost = profile[target].lora_cost_per_rank() * plan.ranks.get(target, 0)
        budget_fraction[rule] = cost / max(plan.budget_used, 1)

    return TrialResult(
        trial=trial, variant=args.variant, target=target, top1=top1,
        target_rank=target_rank, budget_fraction=budget_fraction,
        accuracy_before=acc_before, accuracy_after=acc_after,
    )


def summarise(results: list[TrialResult], signals: list[str]) -> dict:
    n = len(results)
    out: dict = {"n_trials": n, "signals": {}, "rules": {}}
    for signal in signals:
        hits = sum(r.top1[signal] == r.target for r in results)
        ranks = [r.target_rank[signal] for r in results]
        out["signals"][signal] = {
            "top1_rate": hits / n,
            "mean_target_rank": sum(ranks) / n,
            "top3_rate": sum(x <= 3 for x in ranks) / n,
        }
    for rule in {k for r in results for k in r.budget_fraction}:
        fracs = [r.budget_fraction[rule] for r in results if rule in r.budget_fraction]
        out["rules"][rule] = {
            "mean_budget_fraction": sum(fracs) / len(fracs),
            "min_budget_fraction": min(fracs),
        }
    out["mean_accuracy_drop"] = sum(
        r.accuracy_before - r.accuracy_after for r in results
    ) / n
    # P2 as stated in the plan.
    p2_signal = "ggn" if "ggn" in signals else signals[0]
    out["P2_pass"] = bool(
        out["signals"][p2_signal]["top1_rate"] >= 0.95
        and out["rules"].get("twostage", {}).get("mean_budget_fraction", 0.0) >= 0.60
    )
    return out


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="mod97_add")
    p.add_argument("--variant", choices=CORRUPTIONS, default="noise")
    p.add_argument("--scale", type=float, default=1.0,
                   help="noise sigma as a multiple of RMS(W), or the multiplier for 'scale'")
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--targets", nargs="*", default=None,
                   help="modules to corrupt; default cycles over all LoRA targets")
    p.add_argument("--signals", nargs="+", default=["gradnorm", "ggn", "newton", "kfac"])
    p.add_argument("--n-probes", type=int, default=16)
    p.add_argument("--isolate", action="store_true", default=True)
    p.add_argument("--probe-examples", type=int, default=1024)
    p.add_argument("--probe-batch", type=int, default=256)
    p.add_argument("--pretrain-steps", type=int, default=4000)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    base_args = cs1.build_parser().parse_args([
        "--source", args.task, "--target", args.task,
        "--pretrain-steps", str(args.pretrain_steps),
        "--rank", str(args.rank),
        "--d-model", str(args.d_model), "--n-layers", str(args.n_layers),
    ])
    ckpt = cs1.pretrain(base_args)

    candidates = args.targets or list(default_lora_targets(_load(ckpt)))
    results = [
        run_trial(args, base_args, ckpt, t, candidates[t % len(candidates)])
        for t in range(args.trials)
    ]

    summary = summarise(results, args.signals)
    payload = {"args": vars(args), "summary": summary, "trials": [asdict(r) for r in results]}
    out = Path(args.out) if args.out else cs1.RUNS / "planted" / f"{args.task}_{args.variant}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
