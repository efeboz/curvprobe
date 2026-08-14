"""Algorithmic tasks for case study 1.

Both tasks share one tensor format so a single training loop and a single
:class:`~curvalloc.hvp.ProbeTask` serve them:

``input_ids`` (B, T), ``targets`` (B, T), ``loss_mask`` (B, T) -- next-token
prediction with the loss restricted to the answer positions. Everything is
generated on the fly from a seeded ``torch.Generator``; there is no dataset on
disk, which removes an entire class of reproducibility drift.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from curvalloc import ProbeTask

__all__ = ["AlgorithmicTask", "ModularArithmetic", "Sorting", "build_task", "make_probe_task"]


def _masked_cross_entropy(logits: Tensor, batch: dict[str, Tensor]) -> Tensor:
    """Mean cross-entropy over answer positions only.

    The mask is applied by index selection rather than by zeroing losses, so the
    criterion's Hessian w.r.t. ``logits`` has no spurious zero block -- the GGN
    then sees exactly the positions the loss depends on.
    """
    mask = batch["loss_mask"].reshape(-1).bool()
    flat_logits = logits.reshape(-1, logits.shape[-1])[mask]
    flat_targets = batch["targets"].reshape(-1)[mask]
    return nn.functional.cross_entropy(flat_logits, flat_targets)


class AlgorithmicTask:
    """Base: subclasses implement :meth:`sample`."""

    def __init__(self, name: str, vocab_size: int, seq_len: int):
        self.name = name
        self.vocab_size = vocab_size
        self.seq_len = seq_len

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(name={self.name!r}, "
                f"vocab={self.vocab_size}, T={self.seq_len})")

    def sample(self, n: int, generator: torch.Generator) -> dict[str, Tensor]:
        raise NotImplementedError

    def stream(self, batch_size: int, generator: torch.Generator):
        """Infinite seeded batch iterator -- data order is part of the seed."""
        while True:
            yield self.sample(batch_size, generator)

    def loss(self, model: nn.Module, batch: dict[str, Tensor]) -> Tensor:
        return _masked_cross_entropy(model(batch["input_ids"]), batch)

    @torch.no_grad()
    def metrics(self, model: nn.Module, batch: dict[str, Tensor]) -> dict[str, float]:
        logits = model(batch["input_ids"])
        mask = batch["loss_mask"].bool()
        pred = logits.argmax(-1)[mask]
        gold = batch["targets"][mask]
        return {
            "loss": float(_masked_cross_entropy(logits, batch)),
            "accuracy": float((pred == gold).double().mean()),
        }


class ModularArithmetic(AlgorithmicTask):
    """``a ∘ b mod p`` as ``[a, OP, b, EQ] -> c``.

    Vocabulary: ``0..p-1`` are the numbers, ``p`` is OP, ``p+1`` is EQ.
    """

    def __init__(self, p: int = 97, op: str = "add"):
        if op not in ("add", "mul"):
            raise ValueError("op must be 'add' or 'mul'")
        super().__init__(name=f"mod{p}_{op}", vocab_size=p + 2, seq_len=4)
        self.p, self.op = p, op

    def sample(self, n: int, generator: torch.Generator) -> dict[str, Tensor]:
        a = torch.randint(0, self.p, (n,), generator=generator)
        b = torch.randint(0, self.p, (n,), generator=generator)
        c = (a + b) % self.p if self.op == "add" else (a * b) % self.p
        op_tok = torch.full((n,), self.p)
        eq_tok = torch.full((n,), self.p + 1)
        full = torch.stack([a, op_tok, b, eq_tok, c], dim=1)  # (n, 5)
        mask = torch.zeros(n, 4, dtype=torch.long)
        mask[:, 3] = 1
        return {"input_ids": full[:, :-1], "targets": full[:, 1:], "loss_mask": mask}


class Sorting(AlgorithmicTask):
    """Sort ``L`` tokens: ``[x_1..x_L, SEP, y_1..y_L]`` with the loss on ``y``.

    A second task with a different bottleneck (copy + compare rather than a
    group operation), which is what guards E1's conclusions against
    task-specific luck.
    """

    def __init__(self, alphabet: int = 16, length: int = 8, descending: bool = False):
        order = "desc" if descending else "asc"
        super().__init__(name=f"sort{length}_a{alphabet}_{order}", vocab_size=alphabet + 1,
                         seq_len=2 * length)
        self.alphabet, self.length, self.descending = alphabet, length, descending

    def sample(self, n: int, generator: torch.Generator) -> dict[str, Tensor]:
        x = torch.randint(0, self.alphabet, (n, self.length), generator=generator)
        y, _ = torch.sort(x, dim=1, descending=self.descending)
        sep = torch.full((n, 1), self.alphabet)
        full = torch.cat([x, sep, y], dim=1)  # (n, 2L+1)
        mask = torch.zeros(n, 2 * self.length, dtype=torch.long)
        mask[:, self.length :] = 1  # positions predicting y_1..y_L
        return {"input_ids": full[:, :-1], "targets": full[:, 1:], "loss_mask": mask}


def build_task(name: str) -> AlgorithmicTask:
    """``mod{p}_{add|mul}`` | ``sort{L}[_desc]``.

    Transfer pairs must share a vocabulary and a sequence length. Two are used:

    ``mod97_add -> mod97_mul``  the canonical E1. Slow to pretrain (the group
        operation has to be learned) but the budget genuinely binds.
    ``sort8 -> sort8_desc``     a cheap smoke pair. Measured to *saturate*: every
        allocation rule reaches ~0.999 accuracy down to B/4, so it exercises the
        pipeline end to end but cannot separate methods. Do not draw conclusions
        from it -- same caveat as E5 on SST-2.
    """
    if name.startswith("mod"):
        head, _, op = name.partition("_")
        return ModularArithmetic(p=int(head[3:]), op=op or "add")
    if name.startswith("sort"):
        body, _, suffix = name[4:].partition("_")
        return Sorting(length=int(body or 8), descending=(suffix == "desc"))
    raise ValueError(f"unknown task {name!r}")


def make_probe_task(task: AlgorithmicTask) -> ProbeTask:
    """Split the loss into network map and criterion, as the GGN requires."""
    return ProbeTask(
        outputs=lambda model, batch: model(batch["input_ids"]),
        criterion=_masked_cross_entropy,
        batch_size=lambda batch: batch["input_ids"].shape[0],
    )
