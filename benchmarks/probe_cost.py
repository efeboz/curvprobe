"""Probe cost: curvature products per second and peak memory, by mode and size.

The method has to amortise -- profiling is only worth doing if it costs a small
fraction of the fine-tuning run it informs (target: <= 10%). This benchmark
produces the table the README quotes, and the ``equivalent_train_steps`` column
is the honest unit: how many optimiser steps the profile could have bought.

    python benchmarks/probe_cost.py --d-models 64 128 256 --out benchmarks/probe_cost.json
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import resource
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from case_studies.cs1_algorithmic.tasks import build_task, make_probe_task  # noqa: E402

from curvalloc import GGNOperator, HVPOperator  # noqa: E402
from curvalloc.models import TinyTransformer, TinyTransformerConfig  # noqa: E402
from curvalloc.training import TrainConfig, train  # noqa: E402


def peak_rss_mb() -> float:
    """Peak resident set size. ``ru_maxrss`` is bytes on macOS, kilobytes on Linux."""
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / 1e6 if sys.platform == "darwin" else raw / 1e3


def time_matvecs(op, n: int) -> float:
    """Seconds per curvature-vector product, excluding one warm-up call."""
    v = {k: torch.randn_like(t) for k, t in op.params.items()}
    op.matvec(v)
    t0 = time.perf_counter()
    for _ in range(n):
        op.matvec(v)
    return (time.perf_counter() - t0) / n


def time_train_step(model, task, batch_size: int, n: int) -> float:
    """Seconds per optimiser step, for the amortisation column.

    Timed on a copy (training must not perturb the operator benchmarks) and after
    a warm-up pass, since the first optimiser step of a process pays for lazy
    kernel selection and allocator growth.
    """
    def once(steps: int) -> float:
        clone = copy.deepcopy(model)
        gen = torch.Generator().manual_seed(0)
        t0 = time.perf_counter()
        train(clone, task.stream(batch_size, gen), task.loss,
              TrainConfig(steps=steps, log_every=0, eval_every=0, warmup=1))
        return (time.perf_counter() - t0) / steps

    once(max(n // 4, 2))
    return once(n)


def bench_one(d_model: int, n_layers: int, args: argparse.Namespace) -> list[dict]:
    task = build_task(args.task)
    cfg = TinyTransformerConfig(vocab_size=task.vocab_size, d_model=d_model,
                                n_heads=max(d_model // 32, 1), n_layers=n_layers,
                                max_seq=task.seq_len)
    model = TinyTransformer(cfg)
    probe = make_probe_task(task)
    gen = torch.Generator().manual_seed(0)
    batches = [task.sample(args.batch_size, gen) for _ in range(args.n_batches)]
    names = [f"{n}.weight" for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]

    step_s = time_train_step(model, task, args.batch_size, args.train_steps)
    rows = []
    for kind, cls in (("hessian", HVPOperator), ("ggn", GGNOperator)):
        for mode in ("fwd_over_rev", "double_backward"):
            op = cls(model, probe, batches, param_names=names, mode=mode)
            per_matvec = time_matvecs(op, args.repeats)
            rows.append({
                "n_parameters": model.n_parameters(),
                "d_model": d_model, "n_layers": n_layers,
                "operator": kind, "mode": mode,
                "seconds_per_matvec": per_matvec,
                "matvecs_per_second": 1.0 / per_matvec,
                "seconds_per_train_step": step_s,
                "equivalent_train_steps": per_matvec / step_s,
                "peak_rss_mb": peak_rss_mb(),
            })
            print(f"  d={d_model:4d} L={n_layers} {kind:7s} {mode:16s} "
                  f"{1 / per_matvec:8.1f} matvec/s  = {per_matvec / step_s:5.2f} train steps")
    return rows


def main(argv: list[str] | None = None) -> list[dict]:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="mod97_add")
    p.add_argument("--d-models", type=int, nargs="+", default=[64, 128, 256])
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--n-batches", type=int, default=4)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--train-steps", type=int, default=20)
    p.add_argument("--out", type=Path, default=Path("benchmarks/probe_cost.json"))
    args = p.parse_args(argv)

    rows: list[dict] = []
    for d in args.d_models:
        rows.extend(bench_one(d, args.n_layers, args))

    payload = {
        "rows": rows,
        "env": {"torch": torch.__version__, "platform": platform.platform(),
                "threads": torch.get_num_threads()},
        "config": vars(args) | {"out": str(args.out)},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))
    print(f"wrote {args.out}")
    return rows


if __name__ == "__main__":
    main()
