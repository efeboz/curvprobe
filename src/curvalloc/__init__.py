"""Verified curvature profiling and budget allocation for PEFT."""

from .allocate import (
    AllocationPlan,
    allocate,
    permute_ranks,
    spearman,
    uniform_budget,
    uniform_rank_cap,
)
from .estimators import (
    block_newton_gain,
    block_quadrature,
    block_top_eigenvalues,
    hutchinson_diag,
    hutchinson_trace,
    newton_gains,
)
from .hvp import GGNOperator, HVPOperator, ProbeTask, default_lora_targets
from .kfac import KFACFactors, collect_kfac
from .lora import LoRALinear, count_trainable, inject_lora, merge_lora, trainable_parameters
from .profile import SIGNALS, CurvatureProfile, ModuleScore, load_or_compute, profile_model

__version__ = "0.2.0"

__all__ = [
    "AllocationPlan",
    "CurvatureProfile",
    "GGNOperator",
    "HVPOperator",
    "LoRALinear",
    "KFACFactors",
    "ModuleScore",
    "ProbeTask",
    "SIGNALS",
    "allocate",
    "block_newton_gain",
    "block_quadrature",
    "block_top_eigenvalues",
    "newton_gains",
    "collect_kfac",
    "count_trainable",
    "default_lora_targets",
    "hutchinson_diag",
    "hutchinson_trace",
    "inject_lora",
    "load_or_compute",
    "merge_lora",
    "permute_ranks",
    "profile_model",
    "spearman",
    "trainable_parameters",
    "uniform_budget",
    "uniform_rank_cap",
    "__version__",
]
