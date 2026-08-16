"""Planted-sensitivity benchmark: the pipeline's pass/fail gate (prediction P2).

Take a converged model, plant a change whose correct fix is a module we know in
advance, and ask the profiler to find that module. The recovery budget is far too
small to retrain everything, so a misrouted allocation cannot be rescued by
optimisation.

    profiler passes iff  argmax_m score_m == the expected module
    allocator passes iff twostage routes >= 60% of the budget to it

Two families of planted change, and the distinction turned out to matter:

**Task-level (primary).** Rename the tokens on one side of the task and leave the
weights alone. A relabelling of the answer tokens is fixed exactly by ``P @
unembed``; a relabelling of the input tokens is fixed exactly by ``tok_emb[perm]``.
The expected module is a property of the task, not a guess, so this is a fair
test of the profiler.

**Weight-level (secondary, and a weaker test).** Damage one weight matrix
directly. This is what the benchmark did first, and it fails: measured top-1
rates of 0.17-0.25. The reason is not estimator noise. The recovery delta for a
row permutation (``PW - W``) or additive noise is generically full-rank, so a
low-rank adapter on the damaged module is not even the best available repair and
distributed compensation through neighbouring modules can legitimately win. The
variants are kept because "which module did we break" is still a useful
diagnostic, but they are reported separately and do not gate P2.

Caveat that applies to both: a planted change manufactures a large local
gradient, so ``gradnorm`` usually finds it too. This validates the pipeline, not
the superiority of second-order signals. That question belongs to P1 (signal
disagreement) and P3 (matched-budget quality).

    python case_studies/cs1_algorithmic/planted.py --variant label_permute --trials 20
    python case_studies/cs1_algorithmic/planted.py --family weight --variant noise
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from case_studies.cs1_algorithmic import train as cs1  # noqa: E402
from case_studies.cs1_algorithmic.tasks import (  # noqa: E402
    Relabelled,
    build_task,
    make_probe_task,
)
from curvalloc import (  # noqa: E402
    allocate,
    default_lora_targets,
    profile_model,
    uniform_budget,
)
from curvalloc.models import TinyTransformer, TinyTransformerConfig  # noqa: E402

#: Relabelling side keyed by variant name, and the module each one implicates.
TASK_VARIANTS = {"label_permute": "target", "input_permute": "input"}
WEIGHT_VARIANTS = ("noise", "permute_rows", "scale")

P2_TOP1_RATE = 0.95
P2_BUDGET_SHARE = 0.60


@dataclass
class TrialResult:
    trial: int
    variant: str
    expected: str
    top1: dict[str, str]
    expected_rank: dict[str, int]
    budget_fraction: dict[str, float]
    accuracy_before: float
    accuracy_after: float
    #: rank granted to the expected module, as a fraction of ``r_max``.
    rank_saturation: dict[str, float] = field(default_factory=dict)
    #: budget share the expected module would take at ``r_max``. The
    #: preregistered 60% criterion is unreachable whenever this is below 0.6,
    #: no matter how well the allocator ranks modules.
    max_budget_share: float = 0.0
    notes: dict[str, str] = field(default_factory=dict)


def corrupt_module(model: torch.nn.Module, name: str, kind: str, scale: float,
                   generator: torch.Generator) -> None:
    """Damage one weight matrix in place (weight-level family only).

    ``noise``        add N(0, (scale * RMS(W))^2), a smooth calibrated perturbation.
    ``permute_rows`` shuffle output rows: destroys structure, preserves norm.
    ``scale``        multiply by ``scale``: changes magnitude, not direction.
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


def _blocks(model: TinyTransformer, include_embedding: bool) -> dict[str, list[str]]:
    """LoRA targets, optionally plus the token embedding.

    ``input_permute`` expects the embedding to win, and ``nn.Embedding`` is not an
    ``nn.Linear`` so ``default_lora_targets`` skips it. Scoring a weight block is
    architecture-agnostic, so we can profile it; only ``inject_lora`` would balk,
    and this benchmark never injects.
    """
    blocks = default_lora_targets(model)
    if include_embedding:
        blocks["tok_emb"] = ["tok_emb.weight"]
    return blocks


def _score_trial(args, base_args, model, probe_source_task, expected: str,
                 trial: int, acc_before: float, acc_after: float,
                 include_embedding: bool, notes: dict[str, str]) -> TrialResult:
    """Profile, rank the blocks, and check where a matched budget would go."""
    probe_gen = torch.Generator().manual_seed(20_000 + trial)
    n_batches = max(1, args.probe_examples // args.probe_batch)
    batches = [probe_source_task.sample(args.probe_batch, probe_gen) for _ in range(n_batches)]
    blocks = _blocks(model, include_embedding)

    profile = profile_model(
        model, make_probe_task(probe_source_task), batches,
        signals=tuple(args.signals), blocks=blocks,
        n_probes=args.n_probes, seed=trial, isolate=args.isolate,
    )

    top1, expected_rank = {}, {}
    for signal in args.signals:
        order = sorted(profile.modules, key=lambda m: (-m.scores[signal], m.name))
        top1[signal] = order[0].name
        expected_rank[signal] = [m.name for m in order].index(expected) + 1

    budget = uniform_budget(profile, base_args.rank)
    r_max = 4 * base_args.rank
    cost_per_rank = profile[expected].lora_cost_per_rank()
    budget_fraction, rank_saturation = {}, {}
    for rule, signal in (("twostage", "newton"), ("topmass", "ggn"), ("prop", "ggn")):
        if signal not in args.signals:
            continue
        plan = allocate(profile, budget=budget, rule=rule, signal=signal, r_max=r_max)
        granted = plan.ranks.get(expected, 0)
        budget_fraction[rule] = granted * cost_per_rank / max(plan.budget_used, 1)
        rank_saturation[rule] = granted / r_max

    return TrialResult(
        trial=trial, variant=args.variant, expected=expected, top1=top1,
        expected_rank=expected_rank, budget_fraction=budget_fraction,
        rank_saturation=rank_saturation,
        max_budget_share=r_max * cost_per_rank / max(budget, 1),
        accuracy_before=acc_before, accuracy_after=acc_after, notes=notes,
    )


def run_task_trial(args, base_args, ckpt: Path, trial: int) -> TrialResult:
    """Relabel one side of the task; the weights stay exactly as trained."""
    base_task = build_task(args.task)
    relabelled = Relabelled(base_task, TASK_VARIANTS[args.variant], seed=trial)
    model = _load(ckpt)

    eval_gen = torch.Generator().manual_seed(30_000)
    acc_before = base_task.metrics(model, base_task.sample(1024, eval_gen))["accuracy"]
    acc_after = relabelled.metrics(
        model, relabelled.sample(1024, torch.Generator().manual_seed(30_000))
    )["accuracy"]

    return _score_trial(
        args, base_args, model, relabelled, relabelled.expected_module, trial,
        acc_before, acc_after,
        include_embedding=relabelled.expected_module == "tok_emb",
        notes={"side": relabelled.side},
    )


def run_weight_trial(args, base_args, ckpt: Path, trial: int, target: str) -> TrialResult:
    """Damage one weight matrix; the task stays as trained."""
    task = build_task(args.task)
    model = _load(ckpt)
    eval_batch = task.sample(1024, torch.Generator().manual_seed(30_000))
    acc_before = task.metrics(model, eval_batch)["accuracy"]
    corrupt_module(model, target, args.variant, args.scale,
                   torch.Generator().manual_seed(40_000 + trial))
    acc_after = task.metrics(model, eval_batch)["accuracy"]

    return _score_trial(args, base_args, model, task, target, trial,
                        acc_before, acc_after, include_embedding=False,
                        notes={"corrupted": target})


def summarise(results: list[TrialResult], signals: list[str], gating: bool) -> dict:
    n = len(results)
    out: dict = {"n_trials": n, "gating": gating, "signals": {}, "rules": {}}
    for signal in signals:
        ranks = [r.expected_rank[signal] for r in results]
        out["signals"][signal] = {
            "top1_rate": sum(r.top1[signal] == r.expected for r in results) / n,
            "mean_expected_rank": sum(ranks) / n,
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

    signal = "ggn" if "ggn" in signals else signals[0]
    top1 = out["signals"][signal]["top1_rate"]
    share = out["rules"].get("twostage", {}).get("mean_budget_fraction", 0.0)
    saturation = [r.rank_saturation.get("twostage", 0.0) for r in results]
    reachable = sum(r.max_budget_share for r in results) / n

    # Report the preregistered criterion verbatim, then the numbers needed to
    # interpret it. Both parts matter: the gate names `ggn`, but the budget-share
    # form is only attainable when the expected module is expensive enough that
    # r_max ranks of it exceed 60% of B.
    out["P2"] = {
        "preregistered": {
            "gating": gating,
            "signal": signal,
            "top1_rate": top1,
            "top1_required": P2_TOP1_RATE,
            "twostage_budget_share": share,
            "budget_share_required": P2_BUDGET_SHARE,
            "pass": bool(gating and top1 >= P2_TOP1_RATE and share >= P2_BUDGET_SHARE),
        },
        "diagnostics": {
            "top1_rate_by_signal": {s: out["signals"][s]["top1_rate"] for s in signals},
            "max_reachable_budget_share": reachable,
            "budget_share_criterion_attainable": reachable >= P2_BUDGET_SHARE,
            "twostage_rank_saturation": sum(saturation) / n,
        },
    }
    return out


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="mod97_add")
    p.add_argument("--family", choices=["task", "weight"], default="task",
                   help="task-level relabelling (gates P2) or weight-level damage")
    p.add_argument("--variant", default="label_permute",
                   help=f"{'|'.join(TASK_VARIANTS)} or {'|'.join(WEIGHT_VARIANTS)}")
    p.add_argument("--scale", type=float, default=1.0,
                   help="weight family: noise sigma in units of RMS(W), or the multiplier")
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--targets", nargs="*", default=None,
                   help="weight family: modules to damage; default cycles over all targets")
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

    known = set(TASK_VARIANTS) if args.family == "task" else set(WEIGHT_VARIANTS)
    if args.variant not in known:
        p.error(f"variant {args.variant!r} is not in the {args.family} family ({sorted(known)})")

    base_args = cs1.build_parser().parse_args([
        "--source", args.task, "--target", args.task,
        "--pretrain-steps", str(args.pretrain_steps),
        "--rank", str(args.rank),
        "--d-model", str(args.d_model), "--n-layers", str(args.n_layers),
    ])
    ckpt = cs1.pretrain(base_args)

    if args.family == "task":
        results = [run_task_trial(args, base_args, ckpt, t) for t in range(args.trials)]
    else:
        candidates = args.targets or list(default_lora_targets(_load(ckpt)))
        results = [
            run_weight_trial(args, base_args, ckpt, t, candidates[t % len(candidates)])
            for t in range(args.trials)
        ]

    summary = summarise(results, args.signals, gating=args.family == "task")
    payload = {"args": vars(args), "summary": summary, "trials": [asdict(r) for r in results]}
    out = Path(args.out) if args.out else (
        cs1.RUNS / "planted" / f"{args.task}_{args.family}_{args.variant}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
