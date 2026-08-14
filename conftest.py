"""Pytest configuration: make the repo root importable so tests can reach the
case studies (`case_studies.cs1_algorithmic.tasks`) alongside the installed
`curvalloc` package.
"""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def _deterministic():
    """Every test starts from the same RNG state and float32 matmul policy.

    ``highest`` precision matters: TF32/bf16 reductions would put the
    cross-mode agreement checks below their tolerances for reasons unrelated to
    the code under test.
    """
    torch.manual_seed(0)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous)
