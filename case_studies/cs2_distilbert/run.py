"""Run one paired-protocol DistilBERT/GLUE allocation arm."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from case_studies.cs2_distilbert.data import (  # noqa: E402
    GLUE_TASKS,
    accuracy,
    load_glue,
    matthews_corrcoef,
    probe_batches,
)
from curvalloc import (  # noqa: E402
    CurvatureProfile,
    ProbeTask,
    allocate,
    count_trainable,
    inject_lora,
    load_or_compute,
    permute_ranks,
    profile_model,
    uniform_budget,
    uniform_rank_cap,
)
from curvalloc.adalora import (  # noqa: E402
    AdaLoRAConfig,
    AdaLoRAController,
    inject_adalora,
    orthogonality_penalty,
    target_rank_for_budget,
)
from curvalloc.analysis import p1_check  # noqa: E402
from curvalloc.hvp import to_device  # noqa: E402
from curvalloc.lora import apply_unfrozen  # noqa: E402
from curvalloc.profile import probe_hash  # noqa: E402
from curvalloc.training import JsonlLogger, TrainConfig, set_determinism, train  # noqa: E402

DESCRIPTION = (
    "DistilBERT/GLUE fine-tuning under a profiled parameter budget.\n"
    "\n"
    "python3 case_studies/cs2_distilbert/run.py --task cola --alloc rankgain "
    "--signal kfac_gain --seed 0"
)

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "cs2"
PROFILES = ROOT / "profiles" / "cs2"
HEAD_MODULES = ("pre_classifier", "classifier")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def _code_state() -> dict[str, str | bool | None]:
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return {"git_revision": revision, "git_dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"git_revision": None, "git_dirty": None}


# Load the model with eager attention, which the curvature operators require.
#
# HuggingFace defaults to fused SDPA. That kernel has no forward-mode AD rule,
# so `torch.func.jvp` raises NotImplementedError and the `fwd_over_rev` HVP path
# cannot run at all; the fused backward is also incomplete for double-backward.
# Eager attention is a few percent slower and works with both AD paths, which is
# the same trade-off `curvalloc.models.TinyTransformer` makes for the same reason.
def build_model(spec, model_name: str, seed: int):
    from transformers import AutoModelForSequenceClassification

    torch.manual_seed(seed)
    return AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=spec.n_labels, attn_implementation="eager"
    )


# The 6 x 6 transformer weight matrices, excluding the classification head.
#
# The head is trained in full by every arm (it has to be, it is randomly
# initialised), so putting it under the budget would make the comparison
# depend on how much of the budget each rule wastes on it.
def body_lora_targets(model) -> dict[str, list[str]]:
    from torch import nn

    return {
        name: [f"{name}.weight"]
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and not name.endswith(HEAD_MODULES)
    }


def make_probe_task() -> ProbeTask:
    return ProbeTask(
        outputs=lambda m, b: m(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits,
        criterion=lambda o, b: torch.nn.functional.cross_entropy(o, b["labels"]),
        batch_size=lambda b: b["labels"].shape[0],
    )


def loss_fn(model, batch) -> torch.Tensor:
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    return torch.nn.functional.cross_entropy(out.logits, batch["labels"])


@torch.no_grad()
def evaluate(model, batches, metric: str, device: str) -> dict[str, float]:
    model.eval()
    preds, golds, losses = [], [], []
    for batch in batches:
        batch = to_device(batch, device)
        out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        losses.append(float(torch.nn.functional.cross_entropy(out.logits, batch["labels"])))
        preds.append(out.logits.argmax(-1).cpu())
        golds.append(batch["labels"].cpu())
    pred, gold = torch.cat(preds), torch.cat(golds)
    return {
        "eval_loss": sum(losses) / len(losses),
        "accuracy": accuracy(pred, gold),
        "mcc": matthews_corrcoef(pred, gold),
        metric: matthews_corrcoef(pred, gold) if metric == "mcc" else accuracy(pred, gold),
    }


def _cycle(batches, device: str):
    while True:
        for batch in batches:
            yield to_device(batch, device)


# Train only `pre_classifier` + `classifier`; cache the result.
#
# Cached independently of the training seed.  Every paired arm starts from this
# same probed checkpoint; training seeds vary adapter initialisation, dropout and
# data order, not the model whose curvature was measured.
def linear_probe_head(args, data) -> Path:
    head_seed = getattr(args, "head_seed", 0)
    tag = f"{args.model.replace('/', '_')}_{args.task}_h{args.head_steps}_s{head_seed}"
    ckpt = RUNS / "head" / f"{tag}.pt"
    if ckpt.exists() and not args.force_head:
        return ckpt

    model = build_model(data["spec"], args.model, head_seed).to(args.device)
    for name, p in model.named_parameters():
        p.requires_grad_(any(h in name for h in HEAD_MODULES))

    logger = JsonlLogger(ckpt.with_suffix(".jsonl"))
    train(
        model,
        _cycle(data["train"], args.device),
        loss_fn,
        TrainConfig(
            steps=args.head_steps,
            lr=args.head_lr,
            seed=head_seed,
            eval_every=max(args.head_steps // 4, 1),
        ),
        evaluate=lambda m: {
            "split": "head_probe",
            **evaluate(m, data["eval"], data["spec"].metric, args.device),
        },
        logger=logger,
    )
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "task": args.task, "seed": head_seed}, ckpt)
    return ckpt


def load_probed(args, data, ckpt: Path):
    model = build_model(data["spec"], args.model, getattr(args, "head_seed", 0))
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"])
    return model


# One profile of the exact shared head-probed checkpoint, reused by every paired
# training seed.  This matches the calibration protocol and keeps profile noise
# out of the training-seed comparison.
def build_profile(args, data, ckpt: Path | None = None) -> CurvatureProfile:
    profile_args = copy.copy(args)
    profile_ckpt = ckpt or linear_probe_head(profile_args, data)
    model = load_probed(profile_args, data, profile_ckpt).eval()
    batches = probe_batches(data, args.probe_examples, seed=args.profile_seed)
    sig = "-".join(sorted(args.signals))
    checkpoint_hash = _sha256_file(profile_ckpt)
    settings = {
        "lanczos_k": args.lanczos_k,
        "newton_k": args.newton_k,
        "newton_max_blocks": args.newton_max_blocks,
        "kfac_gain_damping_rel": args.kfac_gain_damping_rel,
    }
    settings_hash = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:10]
    key = (
        f"{args.task}_{args.model.replace('/', '_')}_h{args.head_steps}"
        f"_hs{getattr(args, 'head_seed', 0)}"
        f"_ck{checkpoint_hash}_n{args.n_probes}_p{args.probe_examples}"
        f"_s{args.profile_seed}_{settings_hash}_{sig}"
    )

    def compute_profile() -> CurvatureProfile:
        result = profile_model(
            model,
            make_probe_task(),
            batches,
            signals=tuple(args.signals),
            blocks=body_lora_targets(model),
            n_probes=args.n_probes,
            seed=args.profile_seed,
            device=args.probe_device,
            newton_k=args.newton_k,
            lanczos_k=args.lanczos_k,
            newton_max_blocks=args.newton_max_blocks,
            kfac_gain_damping_rel=args.kfac_gain_damping_rel,
        )
        result.meta["checkpoint_hash"] = checkpoint_hash
        return result

    return load_or_compute(
        PROFILES / f"{key}.json",
        compute_profile,
        force=args.force_profile,
        require_signals=args.signals,
        expect={
            "n_probes": args.n_probes,
            "seed": args.profile_seed,
            "probe_hash": probe_hash([to_device(b, "cpu") for b in batches]),
            "checkpoint_hash": checkpoint_hash,
            **settings,
        },
    )


def finetune(args, data, ckpt: Path, profile: CurvatureProfile) -> dict:
    set_determinism(args.seed, strict=False)  # HF kernels are not all deterministic
    model = load_probed(args, data, ckpt)
    spec = data["spec"]
    budget = int(round(uniform_budget(profile, args.rank) * args.budget_frac))
    extra_loss = None
    controller = None
    plan = None

    if args.alloc == "adalora":
        shapes = [(m.d_out, m.d_in) for m in profile.modules]
        final_rank = target_rank_for_budget(shapes, budget)
        inject_adalora(
            model,
            profile.names,
            init_rank=args.adalora_init_rank,
            alpha_ratio=args.alpha_ratio,
            seed=args.seed,
        )
        cfg = AdaLoRAConfig(
            total_steps=args.steps,
            target_total_rank=final_rank * len(profile.names),
            init_rank=args.adalora_init_rank,
            warmup_steps=int(0.1 * args.steps),
            final_steps=int(0.2 * args.steps),
            target_parameter_budget=budget,
        )
        controller = AdaLoRAController(model, cfg)
        extra_loss = lambda m: cfg.orth_weight * orthogonality_penalty(m)  # noqa: E731
        rule_name = "adalora"
    else:
        rank_cap = args.r_max or uniform_rank_cap(profile, budget)
        plan = allocate(
            profile,
            budget=budget,
            rule=args.alloc,
            signal=args.signal,
            r_min=args.r_min,
            r_max=rank_cap,
            log_scores=not args.raw_scores,
            seed=args.seed,
        )
        if args.permute_control:
            plan = permute_ranks(plan, profile, seed=args.permute_seed)
        if plan.unfrozen:
            apply_unfrozen(model, plan)
        else:
            inject_lora(
                model,
                plan,
                alpha_ratio=args.alpha_ratio,
                seed=args.seed,
                scaling_mode=args.lora_scaling,
            )
        rule_name = plan.rule

    # The head is randomly initialised and trained in full by every arm; it sits
    # outside the budget by construction (see body_lora_targets).
    for name, p in model.named_parameters():
        if any(h in name for h in HEAD_MODULES):
            p.requires_grad_(True)
    model.to(args.device)

    prefix = f"{args.task}_{args.run_tag}_" if args.run_tag else f"{args.task}_"
    name = f"{prefix}{rule_name}_{args.signal}_r{args.rank}_f{args.budget_frac:g}_s{args.seed}"
    logger = JsonlLogger(RUNS / args.task / f"{name}.jsonl")
    if plan is not None:
        logger.log(event="plan", **asdict(plan))
    logger.log(event="trainable", total=count_trainable(model))

    order = torch.randperm(len(data["train"]), generator=torch.Generator().manual_seed(args.seed))
    train_batches = [data["train"][int(i)] for i in order]
    train(
        model,
        _cycle(train_batches, args.device),
        loss_fn if extra_loss is None else (lambda m, b: loss_fn(m, b) + extra_loss(m)),
        TrainConfig(
            steps=args.steps,
            lr=args.ft_lr,
            seed=args.seed,
            eval_every=args.eval_every,
            warmup=int(0.06 * args.steps),
        ),
        evaluate=lambda m: {"split": "eval", **evaluate(m, data["eval"], spec.metric, args.device)},
        post_backward=None if controller is None else (lambda _m, s: controller.update(s + 1)),
        logger=logger,
    )

    final = evaluate(model, data["eval"], spec.metric, args.device)
    result = {
        "run": name,
        "task": args.task,
        "experiment": args.run_tag or "legacy",
        "rule": rule_name,
        "signal": args.signal,
        "rank": args.rank,
        "budget_frac": args.budget_frac,
        "budget": budget,
        "budget_used": plan.budget_used if plan else controller.trainable_parameters(),
        "trainable": count_trainable(model),
        "seed": args.seed,
        "metric": spec.metric,
        "final_metric": final[spec.metric],
        "final_accuracy": final["accuracy"],
        "final_mcc": final["mcc"],
        "best_metric": logger.best(spec.metric, "max"),
        "train_seconds": logger.last("seconds", 0.0),
        "ranks": plan.ranks if plan else {},
        "profile_meta": {k: profile.meta[k] for k in ("probe_hash", "n_probes", "wall_clock_s")},
        "protocol": {
            "head_seed": args.head_seed,
            "data_seed": args.data_seed,
            "profile_seed": args.profile_seed,
            "permute_seed": args.permute_seed if args.permute_control else None,
            "lora_scaling": args.lora_scaling,
            "rank_cap": (plan.meta.get("r_max") if plan is not None else None),
            "train_subset": args.train_subset,
            "eval_subset": args.eval_subset,
            "steps": args.steps,
            "ft_lr": args.ft_lr,
        },
        "code": _code_state(),
    }
    logger.log(event="result", **result)
    (RUNS / args.task / f"{name}.json").write_text(json.dumps(result, indent=2, sort_keys=True))
    return result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--task", choices=sorted(GLUE_TASKS), default="cola")
    p.add_argument(
        "--run-tag",
        default="",
        help="artifact namespace, e.g. p3b; prevents protocol revisions overwriting runs",
    )
    p.add_argument("--model", default="distilbert-base-uncased")
    p.add_argument(
        "--alloc",
        default="uniform",
        help=("uniform | prop | topmass | twostage | rankgain | layerselect | random | adalora"),
    )
    p.add_argument("--signal", default="newton")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--budget-frac", type=float, default=1.0)
    p.add_argument("--r-min", type=int, default=0)
    p.add_argument("--r-max", type=int, default=0)
    p.add_argument("--alpha-ratio", type=float, default=2.0)
    p.add_argument("--lora-scaling", choices=("constant", "rank_stable"), default="rank_stable")
    p.add_argument("--permute-control", action="store_true")
    p.add_argument(
        "--permute-seed",
        type=int,
        default=0,
        help="fixed independently of the paired training seed",
    )
    p.add_argument("--raw-scores", action="store_true")
    p.add_argument("--adalora-init-rank", type=int, default=12)

    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--train-subset", type=int, default=None)
    p.add_argument("--eval-subset", type=int, default=None)
    p.add_argument("--head-steps", type=int, default=300)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--steps", type=int, default=1600)
    p.add_argument("--ft-lr", type=float, default=4e-4)
    p.add_argument("--eval-every", type=int, default=200)

    p.add_argument(
        "--signals", nargs="+", default=["gradnorm", "ggn", "newton", "kfac", "kfac_gain"]
    )
    p.add_argument("--n-probes", type=int, default=16)
    p.add_argument("--probe-examples", type=int, default=1024)
    p.add_argument("--profile-seed", type=int, default=0)
    p.add_argument("--lanczos-k", type=int, default=8)
    p.add_argument("--newton-k", type=int, default=12)
    p.add_argument("--kfac-gain-damping-rel", type=float, default=1e-2)
    p.add_argument(
        "--newton-max-blocks",
        type=int,
        default=None,
        help="approximate `newton` on the N largest-gradient blocks; "
        "incomplete profiles are rejected for allocation",
    )
    p.add_argument(
        "--probe-device",
        default="cpu",
        help="probes default to CPU: MPS lacks fp64 and full double-backward",
    )

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--head-seed", type=int, default=0)
    p.add_argument("--data-seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--force-head", action="store_true")
    p.add_argument("--force-profile", action="store_true")
    p.add_argument("--stage", choices=["head", "profile", "finetune", "all"], default="all")
    return p


def main(argv: list[str] | None = None) -> dict | None:
    args = build_parser().parse_args(argv)
    data = load_glue(
        args.task,
        model_name=args.model,
        max_length=args.max_length,
        batch_size=args.batch_size,
        train_subset=args.train_subset,
        eval_subset=args.eval_subset,
        seed=args.data_seed,
    )
    ckpt = linear_probe_head(args, data)
    if args.stage == "head":
        print(f"head-probed checkpoint: {ckpt}")
        return None

    profile = build_profile(args, data, ckpt)
    if args.stage == "profile":
        for m in profile.modules:
            print(m.name, {k: f"{v:.4g}" for k, v in m.scores.items()})
        if {"gradnorm", "ggn"} <= set(profile.signals()):
            p1 = p1_check(profile)
            verdict = "KILLED (2nd order adds nothing)" if p1["killed"] else "proceed"
            print(f"\nP1  rho(gradnorm, ggn) = {p1['spearman']:.3f}  -> {verdict}")
        return None

    result = finetune(args, data, ckpt, profile)
    print(
        json.dumps(
            {k: result[k] for k in ("run", "rule", "budget_used", "trainable", "final_metric")},
            indent=2,
        )
    )
    return result


if __name__ == "__main__":
    main()
