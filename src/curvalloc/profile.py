"""Orchestration: run every requested sensitivity signal over every block.

The output, :class:`CurvatureProfile`, is a plain JSON-serialisable record. It is
the *only* interface between profiling and allocation, which keeps the expensive
half of the pipeline cacheable and lets experiments assert that they never
silently re-profile: a profile carries the seed, the probe-set hash and the
signal settings that produced it.
"""

from __future__ import annotations

import copy
import hashlib
import json
import platform
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from . import estimators as est
from .hvp import (
    GGNOperator,
    HVPOperator,
    ProbeTask,
    block_param_names,
    default_lora_targets,
    to_device,
)
from .kfac import collect_kfac

__all__ = [
    "SIGNALS",
    "ModuleScore",
    "CurvatureProfile",
    "profile_model",
    "probe_hash",
    "load_or_compute",
]

#: Signal ids in increasing order of cost.
SIGNALS: tuple[str, ...] = (
    "gradnorm",  # ‖∇_m L‖²                       -- 1 backward
    "fisher",    # tr(F_m), empirical Fisher diag -- n_examples backwards
    "htrace",    # tr(H_m)                        -- n_probes HVPs
    "hdiag",     # Σ|diag(H_m)|                   -- n_probes HVPs
    "ggn",       # tr(G_m)                        -- n_probes GGN products
    "lanczos",   # λ_max(H_m) (+ top-k spectrum)  -- k HVPs per block
    "newton",    # ½ gᵀ(G_m+λI)⁻¹g                -- k GGN products per block
    "kfac",      # tr(A)tr(B) (+ Kronecker spectrum) -- 1 forward/backward
)


@dataclass
class ModuleScore:
    """All signals for one block, plus the spectra the allocators need."""

    name: str
    n_params: int
    shape: tuple[int, ...]
    scores: dict[str, float] = field(default_factory=dict)
    scores_std: dict[str, float] = field(default_factory=dict)
    top_eigs: list[float] | None = None
    kfac_spectrum: list[float] | None = None
    extras: dict[str, float] = field(default_factory=dict)

    @property
    def d_out(self) -> int:
        return int(self.shape[0])

    @property
    def d_in(self) -> int:
        return int(self.shape[1])

    def lora_cost_per_rank(self) -> int:
        """Trainable parameters added by one extra LoRA rank: ``d_in + d_out``."""
        return self.d_in + self.d_out


@dataclass
class CurvatureProfile:
    modules: list[ModuleScore]
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._index = {m.name: m for m in self.modules}

    def __getitem__(self, name: str) -> ModuleScore:
        return self._index[name]

    def __len__(self) -> int:
        return len(self.modules)

    @property
    def names(self) -> list[str]:
        return [m.name for m in self.modules]

    def signals(self) -> list[str]:
        seen: dict[str, None] = {}
        for m in self.modules:
            for s in m.scores:
                seen[s] = None
        return list(seen)

    def vector(self, signal: str) -> dict[str, float]:
        """``module -> score`` for one signal, missing entries raising."""
        try:
            return {m.name: m.scores[signal] for m in self.modules}
        except KeyError as exc:
            raise KeyError(f"signal {signal!r} not in profile (have {self.signals()})") from exc

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"modules": [asdict(m) for m in self.modules], "meta": self.meta}
        path.write_text(json.dumps(payload, indent=2, sort_keys=True))
        return path

    @staticmethod
    def load(path: str | Path) -> CurvatureProfile:
        payload = json.loads(Path(path).read_text())
        modules = [
            ModuleScore(**{**m, "shape": tuple(m["shape"])}) for m in payload["modules"]
        ]
        return CurvatureProfile(modules=modules, meta=payload.get("meta", {}))


def probe_hash(batches: Sequence[Any]) -> str:
    """Content hash of the probe set; two profiles are comparable iff these match."""
    h = hashlib.sha256()
    stack: list[Any] = list(batches)
    while stack:
        obj = stack.pop(0)
        if torch.is_tensor(obj):
            h.update(str(tuple(obj.shape)).encode())
            h.update(obj.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(obj, dict):
            for k in sorted(obj):
                h.update(k.encode())
                stack.insert(0, obj[k])
        elif isinstance(obj, (list, tuple)):
            stack = list(obj) + stack
        else:
            h.update(repr(obj).encode())
    return h.hexdigest()[:16]


def _split_examples(batch: Any, limit: int) -> list[Any]:
    """Slice a batch into single-example batches (for per-example Fisher)."""
    if torch.is_tensor(batch):
        return [batch[i : i + 1] for i in range(min(batch.shape[0], limit))]
    if isinstance(batch, dict):
        n = min(next(iter(batch.values())).shape[0], limit)
        return [{k: v[i : i + 1] for k, v in batch.items()} for i in range(n)]
    if isinstance(batch, (list, tuple)):
        n = min(batch[0].shape[0], limit)
        return [type(batch)(v[i : i + 1] for v in batch) for i in range(n)]
    raise TypeError(f"cannot split batch of type {type(batch)!r}")


def _empirical_fisher(
    op: HVPOperator, blocks: dict[str, Sequence[str]], max_examples: int
) -> dict[str, float]:
    """tr(F_m) = E_x ‖∇_m L(x)‖², by an explicit loop over single examples.

    Deliberately naive: correct for any task and any model, at the cost of one
    backward pass per example. Cap it with ``fisher_max_examples``; the estimate
    is a mean, so the cap only widens its error bar.
    """
    acc = {m: 0.0 for m in blocks}
    seen = 0
    for batch in op.batches:
        if seen >= max_examples:
            break
        for single in _split_examples(batch, max_examples - seen):
            loss = op.task.loss(op.model, single)
            grads = torch.autograd.grad(loss, op.leaves, allow_unused=True)
            gmap = dict(zip(op.param_names, grads, strict=True))
            for m, names in blocks.items():
                acc[m] += sum(
                    float((gmap[n] ** 2).sum()) for n in names if gmap.get(n) is not None
                )
            seen += 1
    return {m: v / max(seen, 1) for m, v in acc.items()}


def profile_model(
    model: nn.Module,
    task: ProbeTask,
    batches: Sequence[Any],
    *,
    signals: Sequence[str] = ("gradnorm", "htrace", "ggn"),
    blocks: dict[str, Sequence[str]] | None = None,
    n_probes: int = 16,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
    mode: str = "fwd_over_rev",
    isolate: bool = False,
    lanczos_k: int = 8,
    newton_k: int = 12,
    newton_damping: float | None = None,
    newton_damping_rel: float = 1e-2,
    kfac_top: int = 64,
    fisher_max_examples: int = 256,
) -> CurvatureProfile:
    """Compute the requested signals for every block.

    Profiling is w.r.t. the frozen pretrained weights, never w.r.t. LoRA factors:
    at LoRA initialisation (``B = 0``) the curvature in ``(A, B)`` is degenerate.

    Deterministic given ``(seed, probe_hash, signals, n_probes, mode, dtype)``;
    that tuple is recorded in ``meta``.
    """
    unknown = set(signals) - set(SIGNALS)
    if unknown:
        raise ValueError(f"unknown signals {sorted(unknown)}; known: {SIGNALS}")
    blocks = blocks or default_lora_targets(model)
    if not blocks:
        raise ValueError("no target blocks found")

    t0 = time.perf_counter()
    op_kwargs = dict(param_names=block_param_names(blocks), mode=mode,
                     device=device, dtype=dtype)

    # `fisher` and `gradnorm` need only the plain gradient, which the Hessian
    # operator already provides; `kfac` needs no operator at all but still needs
    # one for the parameter template, so fall back to the Hessian operator there.
    need_hessian = bool(
        {"htrace", "hdiag", "lanczos", "fisher", "gradnorm", "newton"} & set(signals)
    )
    need_ggn = bool({"ggn", "newton"} & set(signals))
    need_grad = bool({"gradnorm", "newton"} & set(signals))

    hop = HVPOperator(model, task, batches, **op_kwargs) if need_hessian or not need_ggn else None
    gop = GGNOperator(model, task, batches, **op_kwargs) if need_ggn else None

    scores: dict[str, dict[str, float]] = {}
    stds: dict[str, dict[str, float]] = {}
    extras: dict[str, dict[str, float]] = {m: {} for m in blocks}
    top_eigs: dict[str, list[float]] = {}
    kfac_spec: dict[str, list[float]] = {}
    timings: dict[str, float] = {}

    grad = hop.gradient() if need_grad else None

    for signal in signals:
        s0 = time.perf_counter()
        if signal == "gradnorm":
            scores[signal] = {
                m: float(sum((grad[n] ** 2).sum() for n in names)) for m, names in blocks.items()
            }
        elif signal == "fisher":
            scores[signal] = _empirical_fisher(hop, blocks, fisher_max_examples)
        elif signal in ("htrace", "ggn"):
            op = hop if signal == "htrace" else gop
            st = est.hutchinson_trace(
                op, blocks, n_probes=n_probes, seed=seed, isolate=isolate
            )
            scores[signal], stds[signal] = st.mean, st.std
        elif signal == "hdiag":
            _, st = est.hutchinson_diag(hop, blocks, n_probes=n_probes, seed=seed + 1)
            scores[signal], stds[signal] = st.mean, st.std
        elif signal == "lanczos":
            vals = {}
            for m, names in blocks.items():
                eigs = est.block_top_eigenvalues(hop, names, k=lanczos_k, seed=seed)
                top_eigs[m] = eigs
                vals[m] = eigs[0] if eigs else 0.0
            scores[signal] = vals
        elif signal == "newton":
            gains, quads, lam = est.newton_gains(
                gop, blocks, grad, damping=newton_damping,
                damping_rel=newton_damping_rel, k=newton_k,
            )
            scores[signal] = gains
            for m, q in quads.items():
                extras[m].update({"newton_grad_norm": q.grad_norm,
                                  "newton_theta_max": q.theta_max,
                                  "newton_lambda": lam})
        elif signal == "kfac":
            # Use the operator's private eval() copy so hooks and zero_grad never
            # touch the caller's model.
            kfac_model = (hop or gop).model if (hop or gop) else copy.deepcopy(model).eval()
            factors = collect_kfac(
                kfac_model, task, batches, list(blocks), device=device, dtype=dtype
            )
            scores[signal] = {m: f.trace() for m, f in factors.items()}
            for m, f in factors.items():
                kfac_spec[m] = f.spectrum(top=kfac_top).tolist()
                extras[m]["kfac_effective_rank"] = float(f.effective_rank())
        timings[signal] = time.perf_counter() - s0

    template = (hop or gop).params
    modules = []
    for m, names in blocks.items():
        shape = tuple(template[names[0]].shape)
        modules.append(
            ModuleScore(
                name=m,
                n_params=sum(int(template[n].numel()) for n in names),
                shape=shape,
                scores={s: scores[s][m] for s in signals},
                scores_std={s: stds[s][m] for s in stds if m in stds[s]},
                top_eigs=top_eigs.get(m),
                kfac_spectrum=kfac_spec.get(m),
                extras=extras[m],
            )
        )

    meta = {
        "seed": seed,
        "n_probes": n_probes,
        "signals": list(signals),
        "mode": mode,
        "isolate": isolate,
        "dtype": str(dtype or "default"),
        "device": str(device),
        "probe_hash": probe_hash([to_device(b, "cpu") for b in batches]),
        "n_probe_examples": (hop or gop).n_examples,
        "n_blocks": len(blocks),
        "wall_clock_s": time.perf_counter() - t0,
        "signal_seconds": timings,
        "matvecs": {
            "hessian": hop.stats.matvecs if hop else 0,
            "ggn": gop.stats.matvecs if gop else 0,
        },
        "torch": torch.__version__,
        "platform": platform.platform(),
    }
    return CurvatureProfile(modules=modules, meta=meta)


def load_or_compute(path: str | Path, compute, *, force: bool = False) -> CurvatureProfile:
    """Read a cached profile, or compute and cache it.

    Experiments call this instead of :func:`profile_model` so that a rerun never
    silently re-profiles with different settings.
    """
    path = Path(path)
    if path.exists() and not force:
        return CurvatureProfile.load(path)
    profile = compute()
    profile.save(path)
    return profile
