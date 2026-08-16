"""Calibrate the full-FT ceiling, LoRA learning rate, and paired noise floor."""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from case_studies.cs2_distilbert import run as cs2  # noqa: E402
from case_studies.cs2_distilbert.data import load_glue  # noqa: E402
from curvalloc import (  # noqa: E402
    allocate,
    count_trainable,
    inject_lora,
    uniform_budget,
    uniform_rank_cap,
)
from curvalloc.training import JsonlLogger, TrainConfig, set_determinism, train  # noqa: E402

DESCRIPTION = (
    "Operating-point calibration for case study 2: ceiling, learning-rate sweep,\n"
    "and paired-delta noise floor. Run before a comparison grid."
)


def _train_arm(
    args,
    data,
    ckpt,
    seed,
    *,
    lr,
    full=False,
    rule=None,
    signal="newton",
    profile=None,
    budget_frac=1.0,
):
    # One fine-tuning arm. `full` unfreezes everything as the ceiling reference.
    #
    # Seed after loading, not before: build_model reseeds to args.seed, so seeding
    # first leaves every arm with identical dropout and identical results.
    model = cs2.load_probed(args, data, ckpt)
    set_determinism(seed, strict=False)
    spec = data["spec"]

    if full:
        for p in model.parameters():
            p.requires_grad_(True)
        tag = "full-ft"
    else:
        budget = int(round(uniform_budget(profile, args.rank) * budget_frac))
        rank_cap = uniform_rank_cap(profile, budget)
        plan = allocate(profile, budget=budget, rule=rule, signal=signal, r_max=rank_cap, seed=seed)
        inject_lora(
            model,
            plan,
            seed=seed,
            scaling_mode=args.lora_scaling,
            alpha_ratio=args.alpha_ratio,
        )
        for name, p in model.named_parameters():
            if any(h in name for h in cs2.HEAD_MODULES):
                p.requires_grad_(True)
        tag = f"{rule}@{budget_frac:g}B"

    model.to(args.device)
    # Vary data order across seeds; within a seed it is identical for every arm,
    # which is what makes the deltas paired.
    order = torch.randperm(len(data["train"]), generator=torch.Generator().manual_seed(seed))
    batches = [data["train"][int(i)] for i in order]
    train(
        model,
        cs2._cycle(batches, args.device),
        cs2.loss_fn,
        TrainConfig(
            steps=args.steps,
            lr=lr,
            seed=seed,
            eval_every=0,
            log_every=0,
            warmup=int(0.06 * args.steps),
        ),
        logger=JsonlLogger(None),
    )
    score = cs2.evaluate(model, data["eval"], spec.metric, args.device)[spec.metric]
    print(
        f"    {tag:22s} lr={lr:<7g} seed={seed} trainable={count_trainable(model):>9d} "
        f"{spec.metric}={score:+.4f}",
        flush=True,
    )
    return score


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=DESCRIPTION)
    p.add_argument("--task", default="cola")
    p.add_argument("--model", default="distilbert-base-uncased")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument(
        "--seeds",
        type=int,
        default=8,
        help="at least the final comparison size; 3 seeds cannot size a grid",
    )
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--lrs", type=float, nargs="+", default=[3e-3, 1e-3, 4e-4, 1e-4])
    p.add_argument("--arm", default="rankgain", help="second arm for the noise floor")
    p.add_argument("--arm-signal", default="kfac_gain")
    p.add_argument(
        "--budget-frac",
        type=float,
        default=0.25,
        help="calibrate the exact budget used by the target experiment",
    )
    p.add_argument("--newton-max-blocks", type=int, default=12)
    p.add_argument("--train-subset", type=int, default=2048)
    p.add_argument("--eval-subset", type=int, default=None)
    p.add_argument("--max-length", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--head-steps", type=int, default=300)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--head-seed", type=int, default=0)
    p.add_argument("--data-seed", type=int, default=0)
    p.add_argument("--profile-seed", type=int, default=0)
    p.add_argument("--permute-seed", type=int, default=0)
    p.add_argument("--alpha-ratio", type=float, default=2.0)
    p.add_argument("--lora-scaling", choices=("constant", "rank_stable"), default="rank_stable")
    p.add_argument("--kfac-gain-damping-rel", type=float, default=1e-2)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="runs/cs2/calibration_p3b.json")
    args = p.parse_args(argv)
    args.force_head = False
    args.seed = 0

    data = load_glue(
        args.task,
        model_name=args.model,
        max_length=args.max_length,
        batch_size=args.batch_size,
        train_subset=args.train_subset,
        eval_subset=args.eval_subset,
        seed=args.data_seed,
    )
    metric = data["spec"].metric
    ckpt = cs2.linear_probe_head(args, data)

    # `newton` costs k GGN products per block, so only ask for it if the arm uses it.
    args.signals = ["gradnorm", "kfac", "kfac_gain"]
    if args.arm_signal == "ggn":
        args.signals.append("ggn")
    if args.arm_signal == "newton":
        args.signals.append("newton")
    args.n_probes, args.probe_examples = 16, 512
    args.lanczos_k, args.newton_k, args.probe_device = 8, 12, "cpu"
    args.force_profile = False
    profile = cs2.build_profile(args, data, ckpt)

    out: dict = {"task": args.task, "metric": metric, "steps": args.steps}

    print(f"\n[1/3] ceiling: full fine-tuning ({metric})", flush=True)
    seeds = range(args.seed_start, args.seed_start + args.seeds)
    ceiling = [_train_arm(args, data, ckpt, s, lr=2e-5, full=True) for s in seeds]
    out["ceiling"] = {"scores": ceiling, "mean": sum(ceiling) / len(ceiling)}

    print(
        f"\n[2/3] learning-rate sweep: uniform LoRA at {args.budget_frac:g}B, seed 0",
        flush=True,
    )
    sweep = {
        f"{lr:g}": _train_arm(
            args,
            data,
            ckpt,
            args.seed_start,
            lr=lr,
            rule="uniform",
            profile=profile,
            budget_frac=args.budget_frac,
        )
        for lr in args.lrs
    }
    best_lr = float(max(sweep, key=sweep.get))
    out["lr_sweep"] = sweep
    out["best_lr"] = best_lr

    print(
        f"\n[3/3] noise floor: uniform vs {args.arm} at {args.budget_frac:g}B, lr={best_lr:g}",
        flush=True,
    )
    uni, arm = {}, {}
    for s in range(args.seed_start, args.seed_start + args.seeds):
        uni[s] = _train_arm(
            args,
            data,
            ckpt,
            s,
            lr=best_lr,
            rule="uniform",
            profile=profile,
            budget_frac=args.budget_frac,
        )
        arm[s] = _train_arm(
            args,
            data,
            ckpt,
            s,
            lr=best_lr,
            rule=args.arm,
            signal=args.arm_signal,
            profile=profile,
            budget_frac=args.budget_frac,
        )
    deltas = [arm[s] - uni[s] for s in seeds]
    sd = st.stdev(deltas) if len(deltas) > 1 else float("nan")
    out["noise_floor"] = {
        "uniform": uni,
        "arm": arm,
        "arm_name": args.arm,
        "deltas": deltas,
        "delta_std": sd,
        "raw_std_uniform": st.stdev(uni.values()) if len(uni) > 1 else float("nan"),
        "seeds_for_effect": {f"{e}": round((2 * sd / e) ** 2) for e in (0.05, 0.02, 0.01)},
    }
    out["protocol"] = {
        "budget_frac": args.budget_frac,
        "head_seed": args.head_seed,
        "data_seed": args.data_seed,
        "profile_seed": args.profile_seed,
        "seed_start": args.seed_start,
        "lora_scaling": args.lora_scaling,
        "eval_subset": args.eval_subset,
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True, default=float))
    print("\n" + "=" * 62)
    print(f"ceiling (full FT)   : {out['ceiling']['mean']:+.4f}")
    print("lr sweep            : " + "  ".join(f"{k}={v:+.4f}" for k, v in sweep.items()))
    print(f"best lr             : {best_lr:g}")
    print(
        f"paired-delta std    : {sd:.4f}   (raw uniform std "
        f"{out['noise_floor']['raw_std_uniform']:.4f})"
    )
    print(f"seeds for effect    : {out['noise_floor']['seeds_for_effect']}")
    print(f"wrote {args.out}")
    return out


if __name__ == "__main__":
    main()
