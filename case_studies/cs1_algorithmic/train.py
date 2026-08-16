"""Case study 1 runner: pretrain a tiny transformer, then LoRA-finetune it under
a curvature-guided budget.

The transfer setting is what makes an allocation question well posed: the model
is pretrained on a *source* task and adapted to a *target* task, so the modules
that must change are a property of the task pair rather than of initialisation.

    # pretrain once (cached), then fine-tune under three rules at matched budget
    python case_studies/cs1_algorithmic/train.py --alloc uniform
    python case_studies/cs1_algorithmic/train.py --alloc twostage --signal newton
    python case_studies/cs1_algorithmic/train.py --alloc uniform --permute-control
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # runnable as a plain script

from case_studies.cs1_algorithmic.tasks import build_task, make_probe_task  # noqa: E402
from curvalloc import (  # noqa: E402
    CurvatureProfile,
    allocate,
    count_trainable,
    default_lora_targets,
    inject_lora,
    load_or_compute,
    permute_ranks,
    profile_model,
    uniform_budget,
)
from curvalloc.analysis import p1_check  # noqa: E402
from curvalloc.lora import apply_unfrozen  # noqa: E402
from curvalloc.models import TinyTransformer, TinyTransformerConfig  # noqa: E402
from curvalloc.training import JsonlLogger, TrainConfig, set_determinism, train  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "cs1"
PROFILES = ROOT / "profiles" / "cs1"


def model_config(args: argparse.Namespace) -> TinyTransformerConfig:
    """One architecture spanning both tasks of the transfer pair.

    Vocabulary and context are sized by the union of source and target, so the
    same checkpoint can be adapted across a vocabulary change (mod 97 -> mod 113,
    where the answer is expected to sit in the embedding/unembedding) without a
    shape mismatch.
    """
    src, tgt = build_task(args.source), build_task(args.target)
    return TinyTransformerConfig(
        vocab_size=max(src.vocab_size, tgt.vocab_size),
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        max_seq=max(src.seq_len, tgt.seq_len, 8),
    )


# ------------------------------------------------------------------ pretrain


def pretrain(args: argparse.Namespace) -> Path:
    """Train the base model on the source task; cached by (task, config, seed)."""
    task = build_task(args.source)
    cfg = model_config(args)
    tag = f"{args.source}_v{cfg.vocab_size}t{cfg.max_seq}_d{cfg.d_model}l{cfg.n_layers}"
    ckpt = RUNS / "pretrain" / f"{tag}_s{args.seed}.pt"
    if ckpt.exists() and not args.force_pretrain:
        return ckpt

    gen = set_determinism(args.seed)
    model = TinyTransformer(cfg)
    eval_set = task.eval_batches(4096, args.batch_size, seed=10_000 + args.seed)

    logger = JsonlLogger(ckpt.with_suffix(".jsonl"))
    train(
        model,
        task.stream(args.batch_size, gen),
        task.loss,
        TrainConfig(steps=args.pretrain_steps, lr=args.lr, seed=args.seed, device=args.device),
        evaluate=lambda m: {"split": "eval", **task.metrics_over(m, eval_set)},
        logger=logger,
    )
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(cfg), "state_dict": model.state_dict(),
                "source": args.source, "seed": args.seed}, ckpt)
    return ckpt


# ------------------------------------------------------------------- profile


def _profile_key(args: argparse.Namespace, ckpt: Path) -> str:
    h = hashlib.sha256(ckpt.read_bytes()).hexdigest()[:12]
    return (
        f"{args.source}->{args.target}_{h}_n{args.n_probes}"
        f"_p{args.probe_examples}_seed{args.profile_seed}"
    )


def build_profile(args: argparse.Namespace, ckpt: Path) -> CurvatureProfile:
    task = build_task(args.target)
    payload = torch.load(ckpt, weights_only=False)
    model = TinyTransformer(TinyTransformerConfig(**payload["config"]))
    model.load_state_dict(payload["state_dict"])
    model.eval()

    gen = torch.Generator().manual_seed(20_000 + args.profile_seed)
    n_batches = max(1, args.probe_examples // args.probe_batch)
    batches = [task.sample(args.probe_batch, gen) for _ in range(n_batches)]

    path = PROFILES / f"{_profile_key(args, ckpt)}.json"
    return load_or_compute(
        path,
        lambda: profile_model(
            model,
            make_probe_task(task),
            batches,
            signals=tuple(args.signals),
            blocks=default_lora_targets(model),
            n_probes=args.n_probes,
            seed=args.profile_seed,
            device=args.device,
            dtype=torch.float64 if args.probe_fp64 else None,
            lanczos_k=args.lanczos_k,
            newton_k=args.newton_k,
        ),
        force=args.force_profile,
    )


# ------------------------------------------------------------------ finetune


def finetune(args: argparse.Namespace, ckpt: Path, profile: CurvatureProfile) -> dict:
    task = build_task(args.target)
    gen = set_determinism(args.seed)

    payload = torch.load(ckpt, weights_only=False)
    model = TinyTransformer(TinyTransformerConfig(**payload["config"]))
    model.load_state_dict(payload["state_dict"])

    budget = int(round(uniform_budget(profile, args.rank) * args.budget_frac))
    plan = allocate(
        profile,
        budget=budget,
        rule=args.alloc,
        signal=args.signal,
        r_min=args.r_min,
        r_max=args.r_max or 4 * args.rank,
        log_scores=not args.raw_scores,
        seed=args.seed,
    )
    if args.permute_control:
        plan = permute_ranks(plan, profile, seed=args.seed)

    if plan.unfrozen:
        apply_unfrozen(model, plan)
    else:
        inject_lora(model, plan, alpha_ratio=args.alpha_ratio, seed=args.seed)

    eval_set = task.eval_batches(4096, args.batch_size, seed=30_000)
    name = (
        f"{args.target}_{plan.rule}_{args.signal}_r{args.rank}"
        f"_f{args.budget_frac:g}_s{args.seed}"
    )
    logger = JsonlLogger(RUNS / args.target / f"{name}.jsonl")
    logger.log(event="plan", **asdict(plan), trainable=count_trainable(model))

    train(
        model,
        task.stream(args.batch_size, gen),
        task.loss,
        TrainConfig(steps=args.steps, lr=args.ft_lr, seed=args.seed, device=args.device),
        evaluate=lambda m: {"split": "eval", **task.metrics_over(m, eval_set)},
        logger=logger,
    )

    final = task.metrics_over(model, eval_set)
    train_seconds = logger.last("seconds", 0.0)
    result = {
        "run": name,
        "source": args.source,
        "target": args.target,
        "rule": plan.rule,
        "signal": args.signal,
        "rank": args.rank,
        "budget_frac": args.budget_frac,
        "budget": plan.budget,
        "budget_used": plan.budget_used,
        "trainable": count_trainable(model),
        "seed": args.seed,
        "final_accuracy": final["accuracy"],
        "final_loss": final["loss"],
        "best_accuracy": logger.best("accuracy", "max"),
        "train_seconds": train_seconds,
        "ranks": plan.ranks,
        "unfrozen": plan.unfrozen,
        "profile_meta": {k: profile.meta[k] for k in ("probe_hash", "n_probes", "wall_clock_s")},
    }
    logger.log(event="result", **result)
    (RUNS / args.target / f"{name}.json").write_text(json.dumps(result, indent=2, sort_keys=True))
    return result


# ----------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="mod97_add", help="pretraining task")
    p.add_argument("--target", default="mod97_mul", help="fine-tuning task")
    p.add_argument("--alloc", default="uniform", help="allocation rule")
    p.add_argument("--signal", default="ggn", help="sensitivity signal driving the rule")
    p.add_argument("--rank", type=int, default=4, help="uniform-equivalent rank defining B")
    p.add_argument("--budget-frac", type=float, default=1.0, help="B, B/2, B/4 -> 1, 0.5, 0.25")
    p.add_argument("--r-min", type=int, default=0)
    p.add_argument("--r-max", type=int, default=0, help="0 -> 4x the uniform rank")
    p.add_argument("--alpha-ratio", type=float, default=2.0)
    p.add_argument("--permute-control", action="store_true",
                   help="shuffle the rank multiset across same-cost modules")
    p.add_argument("--raw-scores", action="store_true", help="skip the log compression in `prop`")

    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--pretrain-steps", type=int, default=4000)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--lr", type=float, default=1e-3)
    # 3e-3 measured 3x worse than 1e-3 on mod97_add -> mod97_mul; a mis-set
    # adapter LR swamps any difference between allocation rules.
    p.add_argument("--ft-lr", type=float, default=1e-3)

    p.add_argument("--signals", nargs="+",
                   default=["gradnorm", "htrace", "ggn", "newton", "kfac"])
    p.add_argument("--n-probes", type=int, default=16)
    p.add_argument("--probe-examples", type=int, default=1024)
    p.add_argument("--probe-batch", type=int, default=256)
    p.add_argument("--probe-fp64", action="store_true")
    p.add_argument("--profile-seed", type=int, default=0)
    p.add_argument("--lanczos-k", type=int, default=8)
    p.add_argument("--newton-k", type=int, default=12)

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--force-pretrain", action="store_true")
    p.add_argument("--force-profile", action="store_true")
    p.add_argument("--stage", choices=["pretrain", "profile", "finetune", "all"], default="all")
    return p


def main(argv: list[str] | None = None) -> dict | None:
    args = build_parser().parse_args(argv)
    ckpt = pretrain(args)
    if args.stage == "pretrain":
        print(f"pretrained checkpoint: {ckpt}")
        return None

    profile = build_profile(args, ckpt)
    if args.stage == "profile":
        for m in profile.modules:
            print(m.name, {k: f"{v:.4g}" for k, v in m.scores.items()})
        if {"gradnorm", "ggn"} <= set(profile.signals()):
            p1 = p1_check(profile)
            verdict = "KILLED (2nd order adds nothing)" if p1["killed"] else "proceed"
            print(f"\nP1  rho(gradnorm, ggn) = {p1['spearman']:.3f}  -> {verdict}")
        return None

    result = finetune(args, ckpt, profile)
    headline = ("run", "rule", "budget_used", "trainable", "final_accuracy", "best_accuracy")
    print(json.dumps({k: result[k] for k in headline}, indent=2))
    return result


if __name__ == "__main__":
    main()
