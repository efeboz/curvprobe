"""Matrix-free curvature operators: Hessian and Gauss-Newton vector products.

Two independent implementations of each operator are kept on purpose:

* ``fwd_over_rev`` -- ``torch.func.jvp`` of ``torch.func.grad`` (Hessian), and
  JVP/VJP sandwiching of the criterion Hessian (GGN). Cheapest and the default.
* ``double_backward`` -- classic ``autograd.grad`` of a gradient-vector inner
  product (Hessian), and the double-VJP R-operator (GGN).

They exercise disjoint autograd machinery, so agreement between them is a
non-trivial correctness signal (verification rung 5, ``tests/test_hvp.py``).

Conventions
-----------
* Loss over the probe set is the batch-size-weighted mean of per-batch losses,
  so the operator is invariant to how the probe set is chopped into batches.
* The operator owns a private ``eval()`` copy of the model at the requested
  device/dtype: probes must be deterministic (no dropout) and verification runs
  in float64 on CPU while training may live on MPS/CUDA.
* Curvature is always taken w.r.t. the pretrained weights, never w.r.t. LoRA
  factors -- at LoRA init (B=0) the curvature in (A, B) is degenerate.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from . import paramvec as pv
from .paramvec import ParamVector

__all__ = ["ProbeTask", "CurvatureOperator", "HVPOperator", "GGNOperator", "to_device"]

Mode = str  # "fwd_over_rev" | "double_backward"


def to_device(obj: Any, device: torch.device | str, dtype: torch.dtype | None = None) -> Any:
    """Recursively move a batch to ``device``; cast only floating-point tensors."""
    if torch.is_tensor(obj):
        if dtype is not None and obj.is_floating_point():
            return obj.to(device=device, dtype=dtype)
        return obj.to(device=device)
    if isinstance(obj, dict):
        return {k: to_device(v, device, dtype) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_device(v, device, dtype) for v in obj)
    return obj


def _default_batch_size(batch: Any) -> int:
    """First dimension of the first tensor found, depth-first."""
    if torch.is_tensor(batch):
        return batch.shape[0]
    if isinstance(batch, dict):
        return _default_batch_size(next(iter(batch.values())))
    if isinstance(batch, (list, tuple)):
        return _default_batch_size(batch[0])
    raise TypeError(f"cannot infer batch size from {type(batch)!r}; pass ProbeTask.batch_size")


@dataclass(frozen=True)
class ProbeTask:
    """Split of the loss into a network map and a criterion.

    The split is what makes the Gauss-Newton matrix expressible: with
    ``L(θ) = c(f(θ))``, ``G = J_f^T ∇²c J_f`` is PSD whenever ``c`` is convex in
    its argument (true for cross-entropy and squared error), whereas the full
    Hessian ``H = G + Σ_i ∂c/∂f_i ∇²f_i`` need not be.

    ``criterion`` must reduce over the batch by *mean*, so that batches of
    different sizes can be reweighted consistently.
    """

    outputs: Callable[[nn.Module, Any], Tensor]
    criterion: Callable[[Tensor, Any], Tensor]
    batch_size: Callable[[Any], int] = _default_batch_size

    def loss(self, model: nn.Module, batch: Any) -> Tensor:
        return self.criterion(self.outputs(model, batch), batch)


class _OutputModule(nn.Module):
    """Adapter exposing ``task.outputs`` as a ``forward`` for ``functional_call``."""

    def __init__(self, model: nn.Module, outputs: Callable[[nn.Module, Any], Tensor]):
        super().__init__()
        self.model = model
        self._outputs = outputs

    def forward(self, batch: Any) -> Tensor:  # noqa: D102
        return self._outputs(self.model, batch)


@dataclass
class _OperatorStats:
    matvecs: int = 0
    grad_calls: int = 0
    seconds: float = 0.0


class CurvatureOperator:
    """Base class holding the probe set, the parameter subset, and both AD paths.

    Parameters
    ----------
    param_names
        Coordinates of the operator. Restricting to a subset is exact: the result
        is the corresponding principal submatrix of the full curvature matrix,
        with the remaining parameters held fixed. Defaults to every parameter
        that requires grad.
    copy_model
        Default ``True``: the operator owns a private copy, so constructing one
        never touches the caller's weights or ``requires_grad`` flags. Setting it
        ``False`` saves the copy but *does* rewrite those flags in place -- only
        do so when the caller's model is disposable.
    """

    _PREFIX = "model."

    def __init__(
        self,
        model: nn.Module,
        task: ProbeTask,
        batches: Sequence[Any],
        *,
        param_names: Sequence[str] | None = None,
        mode: Mode = "fwd_over_rev",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        copy_model: bool = True,
    ):
        if mode not in ("fwd_over_rev", "double_backward"):
            raise ValueError(f"unknown mode {mode!r}")
        if not batches:
            raise ValueError("probe set is empty")

        self.task = task
        self.mode = mode
        self.device = (torch.device(device) if device is not None
                       else next(model.parameters()).device)
        self.dtype = dtype
        self.stats = _OperatorStats()

        m = copy.deepcopy(model) if copy_model else model
        m = m.to(device=self.device, dtype=self.dtype) if dtype is not None else m.to(self.device)
        self.model = m.eval()

        all_params = dict(self.model.named_parameters())
        if param_names is None:
            param_names = [n for n, p in all_params.items() if p.requires_grad]
        missing = [n for n in param_names if n not in all_params]
        if missing:
            raise KeyError(f"no such parameters: {missing}")
        self.param_names: tuple[str, ...] = tuple(param_names)

        free = set(self.param_names)
        for name, p in all_params.items():
            p.requires_grad_(name in free)
        self._leaves = [all_params[n] for n in self.param_names]

        self._fixed_state = {
            self._PREFIX + n: t.detach()
            for n, t in list(self.model.named_parameters()) + list(self.model.named_buffers())
            if n not in free
        }
        self._wrapper = _OutputModule(self.model, task.outputs)

        self.batches = [to_device(b, self.device, self.dtype) for b in batches]
        sizes = torch.tensor([float(task.batch_size(b)) for b in self.batches])
        self.batch_weights: list[float] = (sizes / sizes.sum()).tolist()
        self.n_examples = int(sizes.sum().item())

        self._grad_cache: ParamVector | None = None

    # ---------------------------------------------------------------- basics

    @property
    def params(self) -> ParamVector:
        """Current expansion point (detached view of the free parameters)."""
        return {n: p.detach() for n, p in zip(self.param_names, self._leaves, strict=True)}

    @property
    def leaves(self) -> list[Tensor]:
        """The free parameters as autograd leaves, in ``param_names`` order."""
        return self._leaves

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self._leaves)

    def block_dim(self, names: Sequence[str]) -> int:
        params = self.params
        return sum(params[n].numel() for n in names)

    def zeros(self) -> ParamVector:
        return pv.zeros_like(self.params)

    # ------------------------------------------------------------- functional

    def _fmodel_outputs(self, params: ParamVector, batch: Any) -> Tensor:
        state = dict(self._fixed_state)
        state.update({self._PREFIX + k: v for k, v in params.items()})
        return torch.func.functional_call(self._wrapper, state, (batch,))

    def _fmodel_loss(self, params: ParamVector, batch: Any) -> Tensor:
        return self.task.criterion(self._fmodel_outputs(params, batch), batch)

    def loss(self) -> Tensor:
        """Probe-set loss at the current expansion point."""
        with torch.no_grad():
            total = torch.zeros((), device=self.device, dtype=self.dtype or torch.float32)
            for w, batch in zip(self.batch_weights, self.batches, strict=True):
                total = total + w * self.task.loss(self.model, batch)
        return total

    def loss_at(self, params: ParamVector) -> Tensor:
        """Differentiable probe-set loss as a function of the free parameters.

        The entry point for every reference check in :mod:`curvalloc.verify`
        (dense Hessian, finite differences, complex step).
        """
        total = None
        for w, batch in zip(self.batch_weights, self.batches, strict=True):
            term = w * self._fmodel_loss(params, batch)
            total = term if total is None else total + term
        assert total is not None
        return total

    def gradient(self, *, refresh: bool = False) -> ParamVector:
        """∇L over the probe set, cached (the probe set and weights are fixed)."""
        if self._grad_cache is not None and not refresh:
            return self._grad_cache
        acc = self.zeros()
        for w, batch in zip(self.batch_weights, self.batches, strict=True):
            loss = self.task.loss(self.model, batch)
            grads = torch.autograd.grad(loss, self._leaves, allow_unused=True)
            for name, g in zip(self.param_names, grads, strict=True):
                if g is not None:
                    acc[name] = acc[name] + w * g.detach()
        self.stats.grad_calls += len(self.batches)
        self._grad_cache = acc
        return acc

    # --------------------------------------------------------------- matvec

    def matvec(self, v: ParamVector) -> ParamVector:
        """Curvature-vector product accumulated over the probe set."""
        acc = self.zeros()
        for w, batch in zip(self.batch_weights, self.batches, strict=True):
            out = self._batch_matvec(v, batch)
            for k in acc:
                acc[k] = acc[k] + w * out[k]
        self.stats.matvecs += 1
        return acc

    def _batch_matvec(self, v: ParamVector, batch: Any) -> ParamVector:
        raise NotImplementedError

    def block_matvec(self, v: ParamVector, names: Sequence[str]) -> ParamVector:
        """Product with the principal submatrix indexed by ``names``.

        ``v`` is projected onto the block before and after the product, so the
        result is ``P_m C P_m v`` -- exactly the block used by every block score.
        """
        vr = pv.restrict(v, names)
        return pv.restrict(self.matvec(vr), names)

    def block_operator(self, names: Sequence[str]) -> Callable[[Tensor], Tensor]:
        """Flat-vector view of the block operator, for Lanczos and dense checks."""
        template = self.params
        names = list(names)

        def matvec(x: Tensor) -> Tensor:
            v = pv.unflatten(x, template, names)
            return pv.flatten(self.matvec(v), names)

        return matvec

    def quadratic_forms(
        self, v: ParamVector, blocks: dict[str, Sequence[str]]
    ) -> dict[str, Tensor]:
        """⟨v_m, (C v)_m⟩ for every block, from a *single* curvature-vector product.

        For a probe with independent zero-mean entries the cross-block terms
        ``v_m^T C_{mm'} v_{m'}`` vanish in expectation, so this is an unbiased
        estimate of ``tr(C_mm)`` for all blocks at once -- at the price of extra
        variance from those cross terms. Pass a block-supported ``v`` (see
        :func:`curvalloc.estimators.hutchinson_trace` with ``isolate=True``) to
        remove them at ``n_blocks`` times the cost.
        """
        cv = self.matvec(v)
        return {
            m: torch.stack([(v[n] * cv[n]).sum() for n in names]).sum()
            for m, names in blocks.items()
        }


class HVPOperator(CurvatureOperator):
    """``v ↦ ∇²L v`` for the probe-set loss."""

    def _batch_matvec(self, v: ParamVector, batch: Any) -> ParamVector:
        if self.mode == "fwd_over_rev":
            return self._hvp_fwd_over_rev(v, batch)
        return self._hvp_double_backward(v, batch)

    def _hvp_fwd_over_rev(self, v: ParamVector, batch: Any) -> ParamVector:
        def loss_of(p: ParamVector) -> Tensor:
            return self._fmodel_loss(p, batch)

        _, hv = torch.func.jvp(torch.func.grad(loss_of), (self.params,), (v,))
        return hv

    def _hvp_double_backward(self, v: ParamVector, batch: Any) -> ParamVector:
        loss = self.task.loss(self.model, batch)
        grads = torch.autograd.grad(loss, self._leaves, create_graph=True, allow_unused=True)
        gv = None
        for name, g in zip(self.param_names, grads, strict=True):
            if g is None:
                continue
            term = (g * v[name]).sum()
            gv = term if gv is None else gv + term
        if gv is None:
            return self.zeros()
        hv = torch.autograd.grad(gv, self._leaves, allow_unused=True)
        return {
            name: (h.detach() if h is not None else torch.zeros_like(self.params[name]))
            for name, h in zip(self.param_names, hv, strict=True)
        }


class GGNOperator(CurvatureOperator):
    """``v ↦ J^T ∇²c J v`` -- the generalised Gauss-Newton matrix.

    PSD by construction for convex criteria, which makes it the safe default for
    allocation (raw Hessian traces go negative near a non-convex pretrained
    optimum) and the only sound choice for the damped-inverse gain score.
    For cross-entropy with softmax outputs this coincides with the Fisher.
    """

    def _batch_matvec(self, v: ParamVector, batch: Any) -> ParamVector:
        if self.mode == "fwd_over_rev":
            return self._ggn_fwd_over_rev(v, batch)
        return self._ggn_double_backward(v, batch)

    def _ggn_fwd_over_rev(self, v: ParamVector, batch: Any) -> ParamVector:
        def out_of(p: ParamVector) -> Tensor:
            return self._fmodel_outputs(p, batch)

        def crit(o: Tensor) -> Tensor:
            return self.task.criterion(o, batch)

        params = self.params
        out, jv = torch.func.jvp(out_of, (params,), (v,))
        _, hjv = torch.func.jvp(torch.func.grad(crit), (out.detach(),), (jv,))
        _, vjp_fn = torch.func.vjp(out_of, params)
        return vjp_fn(hjv)[0]

    def _ggn_double_backward(self, v: ParamVector, batch: Any) -> ParamVector:
        # R-operator by double VJP: g(u) = J^T u is linear in u, so d(g·v)/du = J v.
        out = self.task.outputs(self.model, batch)
        u = torch.zeros_like(out, requires_grad=True)
        jt_u = torch.autograd.grad(out, self._leaves, grad_outputs=u, create_graph=True,
                                   allow_unused=True)
        gv = None
        for name, g in zip(self.param_names, jt_u, strict=True):
            if g is None:
                continue
            term = (g * v[name]).sum()
            gv = term if gv is None else gv + term
        if gv is None:
            return self.zeros()
        jv = torch.autograd.grad(gv, u, retain_graph=True)[0]

        od = out.detach().requires_grad_(True)
        gl = torch.autograd.grad(self.task.criterion(od, batch), od, create_graph=True)[0]
        hjv = torch.autograd.grad((gl * jv.detach()).sum(), od)[0]

        gvec = torch.autograd.grad(out, self._leaves, grad_outputs=hjv, allow_unused=True)
        return {
            name: (g.detach() if g is not None else torch.zeros_like(self.params[name]))
            for name, g in zip(self.param_names, gvec, strict=True)
        }


def make_operator(kind: str, *args: Any, **kwargs: Any) -> CurvatureOperator:
    """``kind`` in {"hessian", "ggn"}."""
    if kind == "hessian":
        return HVPOperator(*args, **kwargs)
    if kind == "ggn":
        return GGNOperator(*args, **kwargs)
    raise ValueError(f"unknown operator kind {kind!r}")


def default_lora_targets(model: nn.Module, *, include_bias: bool = False) -> dict[str, list[str]]:
    """Blocks = the weight matrix of every non-embedding ``nn.Linear``.

    Returns ``module name -> parameter names`` in a deterministic order.
    """
    blocks: dict[str, list[str]] = {}
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        names = [f"{name}.weight"]
        if include_bias and mod.bias is not None:
            names.append(f"{name}.bias")
        blocks[name] = names
    return blocks


def block_param_names(blocks: dict[str, Iterable[str]]) -> list[str]:
    seen: dict[str, None] = {}
    for names in blocks.values():
        for n in names:
            seen[n] = None
    return list(seen)
