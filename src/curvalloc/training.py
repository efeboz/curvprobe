"""A deliberately small, seeded training loop shared by both case studies.

Kept in the library rather than in the case studies so that every allocation
rule is trained by *identical* code -- the comparison in §3.4 of the plan is only
meaningful if the optimiser, schedule and data order are bit-identical across
methods for a given seed.
"""

from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

__all__ = ["TrainConfig", "JsonlLogger", "set_determinism", "train"]


def set_determinism(seed: int, *, strict: bool = True) -> torch.Generator:
    """Seed every RNG this project touches; returns a torch Generator for data.

    ``strict`` also forbids nondeterministic kernels, which is what makes the M0
    acceptance test ("same loss curve twice, bit-for-bit on CPU") meaningful.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if strict:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
    return torch.Generator().manual_seed(seed)


@dataclass
class TrainConfig:
    steps: int = 2000
    lr: float = 1e-3
    weight_decay: float = 0.0
    warmup: int = 100
    grad_clip: float | None = 1.0
    eval_every: int = 200
    log_every: int = 100
    seed: int = 0
    device: str = "cpu"
    betas: tuple[float, float] = (0.9, 0.98)
    extra: dict[str, Any] = field(default_factory=dict)


class JsonlLogger:
    """Append-only metric log. One JSON object per line, no buffering surprises."""

    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self.records: list[dict[str, Any]] = []
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("")

    def log(self, **record: Any) -> None:
        self.records.append(record)
        if self.path:
            with self.path.open("a") as fh:
                fh.write(json.dumps(record, sort_keys=True) + "\n")

    def last(self, key: str, default: Any = None) -> Any:
        for rec in reversed(self.records):
            if key in rec:
                return rec[key]
        return default

    def best(self, key: str, mode: str = "max") -> Any:
        vals = [r[key] for r in self.records if key in r]
        if not vals:
            return None
        return max(vals) if mode == "max" else min(vals)


def _lr_lambda(cfg: TrainConfig) -> Callable[[int], float]:
    """Linear warmup then cosine decay to 10% of peak."""

    def fn(step: int) -> float:
        if step < cfg.warmup:
            return (step + 1) / max(cfg.warmup, 1)
        t = (step - cfg.warmup) / max(cfg.steps - cfg.warmup, 1)
        return 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * min(t, 1.0)))

    return fn


def train(
    model: nn.Module,
    data: Iterable[Any] | Iterator[Any],
    loss_fn: Callable[[nn.Module, Any], torch.Tensor],
    cfg: TrainConfig,
    *,
    evaluate: Callable[[nn.Module], dict[str, float]] | None = None,
    post_backward: Callable[[nn.Module, int], None] | None = None,
    logger: JsonlLogger | None = None,
) -> JsonlLogger:
    """AdamW over the model's trainable parameters only.

    ``data`` must be an iterator yielding one batch per step; seeding it is the
    caller's job so that data order is part of the reproducible seed.

    ``post_backward(model, step)`` runs after ``loss.backward()`` and before
    ``optimizer.step()``. That window is the only place where a method can read
    ``|w · ∇w|`` for the current step -- AdaLoRA's importance statistic needs it,
    and a hook on the loss tensor would fire too early.
    """
    logger = logger or JsonlLogger(None)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("no trainable parameters -- did injection freeze everything?")
    opt = torch.optim.AdamW(params, lr=cfg.lr, betas=cfg.betas, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(cfg))
    it = iter(data)
    t0 = time.perf_counter()

    logger.log(event="start", config=asdict(cfg),
               trainable=sum(p.numel() for p in params),
               total=sum(p.numel() for p in model.parameters()))

    for step in range(cfg.steps):
        model.train()
        batch = next(it)
        loss = loss_fn(model, batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if post_backward is not None:
            post_backward(model, step)
        if cfg.grad_clip:
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        sched.step()

        if cfg.log_every and (step % cfg.log_every == 0 or step == cfg.steps - 1):
            logger.log(step=step, train_loss=float(loss.detach()),
                       lr=sched.get_last_lr()[0], seconds=time.perf_counter() - t0)
        if evaluate and cfg.eval_every and (
            step % cfg.eval_every == 0 or step == cfg.steps - 1
        ):
            model.eval()
            with torch.no_grad():
                logger.log(step=step, **evaluate(model))

    logger.log(event="end", seconds=time.perf_counter() - t0)
    return logger
