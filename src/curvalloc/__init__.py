"""curvalloc -- curvature-guided budget allocation for parameter-efficient fine-tuning.

Classical first- and second-order parameter sensitivity analysis, transplanted
from scientific computing into the PEFT setting: probe the *frozen* pretrained
model with matrix-free curvature estimators, then spend a fixed trainable-
parameter budget where the second-order model says it buys the most loss
reduction.

Pipeline::

    profile_model(model, task, batches)   ->  CurvatureProfile   (cacheable)
    allocate(profile, budget=B, rule=...) ->  AllocationPlan
    inject_lora(model, plan)              ->  model ready to fine-tune

The claim is an allocation *instrument*, not a new PEFT method; what is new is
that every estimator in it is checked against an exact reference
(:mod:`curvalloc.verify`).
"""

from .allocate import AllocationPlan, allocate, permute_ranks, spearman, uniform_budget
from .estimators import (
    block_newton_gain,
    block_quadrature,
    block_top_eigenvalues,
    hutchinson_diag,
    hutchinson_trace,
    newton_gains,
)
from .hvp import GGNOperator, HVPOperator, ProbeTask, default_lora_targets
from .kfac import collect_kfac
from .lora import LoRALinear, count_trainable, inject_lora, merge_lora, trainable_parameters
from .profile import SIGNALS, CurvatureProfile, ModuleScore, load_or_compute, profile_model

__version__ = "0.1.0"

__all__ = [
    "AllocationPlan",
    "CurvatureProfile",
    "GGNOperator",
    "HVPOperator",
    "LoRALinear",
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
    "__version__",
]
