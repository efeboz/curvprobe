"""Shared fixtures: the three models the verification ladder climbs.

* ``quadratic`` -- loss ½xᵀAx with ``A`` known, so the Hessian is exact by
  construction (rung 1);
* ``mlp`` -- ≤3k parameters in float64, small enough for a dense Hessian (rungs
  2-4). ``tanh`` throughout, so the complex-step check is applicable;
* ``tiny_transformer`` -- the real cs1 architecture in float32 (rung 5).
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from curvalloc import ProbeTask
from curvalloc.models import TinyTransformer, TinyTransformerConfig


class Quadratic(nn.Module):
    """``outputs = x``; paired with a ½xᵀAx criterion the Hessian *is* ``A``."""

    def __init__(self, A: torch.Tensor):
        super().__init__()
        self.register_buffer("A", A)
        self.x = nn.Parameter(torch.linspace(-1, 1, A.shape[0], dtype=A.dtype))

    def forward(self, _batch) -> torch.Tensor:
        return self.x


class TanhMLP(nn.Module):
    """Analytic everywhere: required for the complex-step rung."""

    def __init__(self, d_in=6, hidden=10, n_classes=3, dtype=torch.float64):
        super().__init__()
        self.fc1 = nn.Linear(d_in, hidden, dtype=dtype)
        self.fc2 = nn.Linear(hidden, hidden, dtype=dtype)
        self.head = nn.Linear(hidden, n_classes, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))


@pytest.fixture
def quadratic():
    torch.manual_seed(0)
    n = 12
    M = torch.randn(n, n, dtype=torch.float64)
    A = (M + M.T) / 2 + n * torch.eye(n, dtype=torch.float64)  # SPD, well conditioned
    model = Quadratic(A)
    task = ProbeTask(
        outputs=lambda m, b: m(b),
        criterion=lambda o, b: 0.5 * (o @ (A @ o)),
        batch_size=lambda b: 1,
    )
    batches = [torch.zeros(1, 1, dtype=torch.float64)]
    return model, task, batches, A


@pytest.fixture
def mlp():
    torch.manual_seed(0)
    model = TanhMLP()
    task = ProbeTask(
        outputs=lambda m, b: m(b[0]),
        criterion=lambda o, b: nn.functional.cross_entropy(o, b[1]),
    )
    batches = [
        (torch.randn(8, 6, dtype=torch.float64), torch.randint(0, 3, (8,)))
        for _ in range(2)
    ]
    return model, task, batches


@pytest.fixture
def tiny_transformer():
    torch.manual_seed(0)
    cfg = TinyTransformerConfig(vocab_size=17, d_model=32, n_heads=2, n_layers=2, max_seq=8)
    model = TinyTransformer(cfg)
    task = ProbeTask(
        outputs=lambda m, b: m(b[0]),
        criterion=lambda o, b: nn.functional.cross_entropy(
            o.reshape(-1, o.shape[-1]), b[1].reshape(-1)
        ),
    )
    batches = [
        (torch.randint(0, 17, (4, 8)), torch.randint(0, 17, (4, 8)))
        for _ in range(2)
    ]
    return model, task, batches
