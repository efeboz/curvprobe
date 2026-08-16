"""GLUE data for case study 2, materialised as a fixed list of batches.

Batches are built once, seeded, and reused verbatim across every method and
every seed. That is what makes the paired-seed protocol meaningful: with the
same seed, two methods see identical initialisation *and* identical data order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

__all__ = ["GlueSpec", "GLUE_TASKS", "load_glue", "matthews_corrcoef", "accuracy"]


@dataclass(frozen=True)
class GlueSpec:
    name: str
    keys: tuple[str, ...]
    n_labels: int
    metric: str


GLUE_TASKS: dict[str, GlueSpec] = {
    # CoLA is the headline task: unsaturated at these budgets, so the budget
    # actually binds. SST-2 saturates near 90% at any budget, so it is a sanity
    # run only.
    "cola": GlueSpec("cola", ("sentence",), 2, "mcc"),
    "sst2": GlueSpec("sst2", ("sentence",), 2, "accuracy"),
}


def _require(module: str):
    try:
        return __import__(module)
    except ModuleNotFoundError as exc:  # pragma: no cover - optional extra
        raise ModuleNotFoundError(
            f"case study 2 needs {module}: pip install 'curvalloc[cs2]'"
        ) from exc


def _batches(encoded: dict[str, torch.Tensor], labels: torch.Tensor, batch_size: int,
             order: torch.Tensor) -> list[dict[str, torch.Tensor]]:
    out = []
    for i in range(0, order.numel(), batch_size):
        idx = order[i : i + batch_size]
        out.append({**{k: v[idx] for k, v in encoded.items()}, "labels": labels[idx]})
    return out


def load_glue(
    task: str,
    *,
    model_name: str = "distilbert-base-uncased",
    max_length: int = 128,
    batch_size: int = 32,
    train_subset: int | None = None,
    eval_subset: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Tokenise one GLUE task into fixed train/eval/probe batch lists.

    ``probe`` is a disjoint slice of the *training* split: profiling must never
    see evaluation data, and reusing the first training batches would correlate
    the profile with the first optimiser steps.
    """
    _require("transformers")
    _require("datasets")
    from datasets import load_dataset
    from transformers import AutoTokenizer

    spec = GLUE_TASKS[task]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    raw = load_dataset("glue", task)

    def encode(split, limit: int | None):
        rows = split.select(range(min(limit, len(split)) if limit else len(split)))
        enc = tokenizer(*[rows[k] for k in spec.keys], truncation=True,
                        padding="max_length", max_length=max_length, return_tensors="pt")
        return {k: enc[k] for k in ("input_ids", "attention_mask")}, torch.tensor(rows["label"])

    g = torch.Generator().manual_seed(seed)
    train_enc, train_y = encode(raw["train"], train_subset)
    eval_enc, eval_y = encode(raw["validation"], eval_subset)
    order = torch.randperm(train_y.numel(), generator=g)

    return {
        "spec": spec,
        "train": _batches(train_enc, train_y, batch_size, order),
        "eval": _batches(eval_enc, eval_y, batch_size, torch.arange(eval_y.numel())),
        "n_train": int(train_y.numel()),
        "n_eval": int(eval_y.numel()),
        "tokenizer": tokenizer,
    }


def probe_batches(data: dict[str, Any], n_examples: int, *, seed: int = 0) -> list[dict]:
    """A disjoint, seeded slice of the training batches, used only for profiling."""
    g = torch.Generator().manual_seed(1000 + seed)
    n_batches = max(1, n_examples // len(data["train"][0]["labels"]))
    idx = torch.randperm(len(data["train"]), generator=g)[:n_batches]
    return [data["train"][int(i)] for i in idx]


def matthews_corrcoef(pred: torch.Tensor, gold: torch.Tensor) -> float:
    """MCC for binary labels: CoLA's metric, and far more seed-sensitive than accuracy.

    Computed from the confusion matrix directly to avoid a scikit-learn dependency.
    """
    tp = int(((pred == 1) & (gold == 1)).sum())
    tn = int(((pred == 0) & (gold == 0)).sum())
    fp = int(((pred == 1) & (gold == 0)).sum())
    fn = int(((pred == 0) & (gold == 1)).sum())
    denom = float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / denom**0.5 if denom > 0 else 0.0


def accuracy(pred: torch.Tensor, gold: torch.Tensor) -> float:
    return float((pred == gold).double().mean())
