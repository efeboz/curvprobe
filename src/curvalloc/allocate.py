"""Allocate a fixed trainable-parameter budget from a curvature profile."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .profile import CurvatureProfile, ModuleScore

__all__ = [
    "AllocationPlan",
    "RULES",
    "allocate",
    "uniform_budget",
    "uniform_rank_cap",
    "plan_cost",
    "permute_ranks",
]

RULES: tuple[str, ...] = (
    "uniform",
    "prop",
    "topmass",
    "twostage",
    "rankgain",
    "layerselect",
    "random",
)


@dataclass
class AllocationPlan:
    ranks: dict[str, int]
    budget: int
    budget_used: int
    rule: str
    signal: str
    unfrozen: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def active(self) -> dict[str, int]:
        return {m: r for m, r in self.ranks.items() if r > 0}

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, sort_keys=True))
        return path

    @staticmethod
    def load(path: str | Path) -> AllocationPlan:
        return AllocationPlan(**json.loads(Path(path).read_text()))

    def summary(self) -> str:
        act = self.active
        return (
            f"{self.rule}/{self.signal}: {len(act)}/{len(self.ranks)} modules, "
            f"ranks {min(act.values(), default=0)}-{max(act.values(), default=0)}, "
            f"{self.budget_used}/{self.budget} params "
            f"({100 * self.budget_used / max(self.budget, 1):.1f}%)"
        )


def _cost(m: ModuleScore) -> int:
    return m.lora_cost_per_rank()


def uniform_budget(profile: CurvatureProfile, rank: int) -> int:
    """Return the LoRA parameter budget for uniform ``rank``."""
    return rank * sum(_cost(m) for m in profile.modules)


def uniform_rank_cap(profile: CurvatureProfile, budget: int, multiplier: int = 4) -> int:
    """Cap concentration relative to the uniform rank affordable at ``budget``."""
    if multiplier < 1:
        raise ValueError("multiplier must be >= 1")
    per_round = sum(_cost(m) for m in profile.modules)
    uniform_rank = budget // per_round if per_round else 0
    return multiplier * max(uniform_rank, 1)


def plan_cost(profile: CurvatureProfile, ranks: dict[str, int]) -> int:
    return sum(profile[m].lora_cost_per_rank() * r for m, r in ranks.items())


def _fit_budget(
    ranks: dict[str, int],
    costs: dict[str, int],
    budget: int,
    r_min: int,
    r_max: int,
    priority: dict[str, float],
) -> dict[str, int]:
    ranks = {m: min(max(r, r_min), r_max) for m, r in ranks.items()}
    order_up = sorted(ranks, key=lambda m: (-priority[m], m))
    order_down = sorted(ranks, key=lambda m: (priority[m], m))
    total = sum(costs[m] * r for m, r in ranks.items())

    while total > budget:
        for m in order_down:
            if ranks[m] > r_min:
                ranks[m] -= 1
                total -= costs[m]
                break
        else:  # every module already at r_min and still over budget
            break

    progress = True
    while progress:
        progress = False
        for m in order_up:
            if ranks[m] < r_max and total + costs[m] <= budget:
                ranks[m] += 1
                total += costs[m]
                progress = True
    return ranks


def _positive(scores: dict[str, float], *, log: bool, floor_rel: float = 1e-6) -> dict[str, float]:
    """Floor signed scores and optionally log-compress their dynamic range."""
    hi = max(scores.values())
    if hi <= 0:
        return {m: 1.0 for m in scores}  # degenerate signal -> uniform
    floor = hi * floor_rel
    clipped = {m: max(s, floor) for m, s in scores.items()}
    if not log:
        return clipped
    return {m: math.log(s / floor) for m, s in clipped.items()}


def _rule_uniform(profile: CurvatureProfile, budget: int, r_min: int, r_max: int) -> dict[str, int]:
    costs = {m.name: _cost(m) for m in profile.modules}
    per_round = sum(costs.values())
    r = min(budget // per_round, r_max) if per_round else 0
    ranks = {m: r for m in costs}
    return _fit_budget(ranks, costs, budget, r_min, r_max, {m: -costs[m] for m in costs})


def _rule_prop(
    profile: CurvatureProfile, budget: int, signal: str, r_min: int, r_max: int, log: bool
) -> dict[str, int]:
    costs = {m.name: _cost(m) for m in profile.modules}
    w = _positive(profile.vector(signal), log=log)
    denom = sum(w[m] * costs[m] for m in costs)
    kappa = budget / denom if denom > 0 else 0.0
    ranks = {m: int(round(kappa * w[m])) for m in costs}
    return _fit_budget(ranks, costs, budget, r_min, r_max, w)


def _rank_shape(seq: Sequence[float] | None, r_max: int) -> list[float]:
    if r_max <= 0:
        return []  # no rank is affordable; the knapsack will allocate nothing
    if not seq:
        return [1.0 / r for r in range(1, r_max + 1)]
    vals = [max(float(v), 0.0) for v in seq[:r_max]]
    head = vals[0] if vals[0] > 0 else 1.0
    shape = [v / head for v in vals]
    for r in range(len(shape) + 1, r_max + 1):
        shape.append(shape[-1] * (r - 1) / r)
    return shape


def _decay(mod: ModuleScore, signal: str, r_max: int) -> list[float]:
    base = max(mod.scores.get(signal, 0.0), 0.0)
    return [base * s for s in _rank_shape(mod.kfac_spectrum or mod.top_eigs, r_max)]


def _greedy_knapsack(
    profile: CurvatureProfile,
    budget: int,
    value: dict[str, list[float]],
    r_min: int,
    r_max: int,
) -> dict[str, int]:
    costs = {m.name: _cost(m) for m in profile.modules}
    ranks = {m: r_min for m in costs}
    total = sum(costs[m] * r_min for m in costs)

    def marginal(m: str) -> float:
        r = ranks[m]
        return value[m][r] / costs[m] if r < r_max and r < len(value[m]) else float("-inf")

    while True:
        best, best_v = None, float("-inf")
        for m in sorted(costs):  # sorted() makes ties deterministic
            if total + costs[m] > budget:
                continue
            v = marginal(m)
            if v > best_v:
                best, best_v = m, v
        if best is None or best_v == float("-inf"):
            break
        ranks[best] += 1
        total += costs[best]
    return ranks


def _rule_topmass(
    profile: CurvatureProfile, budget: int, signal: str, r_min: int, r_max: int
) -> dict[str, int]:
    value = {m.name: _decay(m, signal, r_max) for m in profile.modules}
    return _greedy_knapsack(profile, budget, value, r_min, r_max)


def _rule_twostage(
    profile: CurvatureProfile,
    budget: int,
    r_min: int,
    r_max: int,
    *,
    gain_signal: str = "newton",
    log: bool,
) -> dict[str, int]:
    if gain_signal == "newton" and profile.meta.get("newton_complete") is False:
        raise ValueError(
            "twostage cannot allocate from an incomplete Newton shortlist; "
            "profile every block or use rankgain/kfac_gain"
        )
    gains = _positive(profile.vector(gain_signal), log=log)
    total_gain = sum(gains.values()) or 1.0
    value: dict[str, list[float]] = {}
    for mod in profile.modules:
        w = gains[mod.name] / total_gain
        shape = _rank_shape(mod.kfac_spectrum, r_max)
        value[mod.name] = [w * s for s in shape]
    return _greedy_knapsack(profile, budget, value, r_min, r_max)


def _rule_rankgain(
    profile: CurvatureProfile, budget: int, r_min: int, r_max: int
) -> dict[str, int]:
    missing = [m.name for m in profile.modules if not m.kfac_gain_spectrum]
    if missing:
        raise ValueError(
            "rankgain requires a profile containing `kfac_gain`; "
            f"missing spectra for {missing[:3]}{'...' if len(missing) > 3 else ''}"
        )
    value = {
        m.name: [max(float(v), 0.0) for v in m.kfac_gain_spectrum[:r_max]] for m in profile.modules
    }
    return _greedy_knapsack(profile, budget, value, r_min, r_max)


def _rule_random(
    profile: CurvatureProfile, budget: int, r_min: int, r_max: int, seed: int
) -> dict[str, int]:
    rng = random.Random(seed)
    costs = {m.name: _cost(m) for m in profile.modules}
    w = {m: rng.random() for m in costs}
    denom = sum(w[m] * costs[m] for m in costs)
    scale = budget / denom if denom else 0.0
    ranks = {m: int(round(scale * w[m])) for m in costs}
    return _fit_budget(ranks, costs, budget, r_min, r_max, w)


def _rule_layerselect(profile: CurvatureProfile, budget: int, signal: str) -> tuple[list[str], int]:
    order = sorted(profile.modules, key=lambda m: (-m.scores.get(signal, 0.0), m.name))
    chosen, used = [], 0
    for mod in order:
        if used + mod.n_params > budget:
            continue
        chosen.append(mod.name)
        used += mod.n_params
    return chosen, used


def allocate(
    profile: CurvatureProfile,
    *,
    budget: int,
    rule: str = "topmass",
    signal: str = "ggn",
    r_min: int = 0,
    r_max: int = 32,
    log_scores: bool = True,
    seed: int = 0,
) -> AllocationPlan:
    """Allocate ``budget`` trainable parameters using one registered rule."""
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; known: {RULES}")
    if r_max < r_min:
        raise ValueError("r_max < r_min")

    unfrozen: list[str] = []
    if rule == "uniform":
        ranks = _rule_uniform(profile, budget, r_min, r_max)
    elif rule == "prop":
        ranks = _rule_prop(profile, budget, signal, r_min, r_max, log_scores)
    elif rule == "topmass":
        ranks = _rule_topmass(profile, budget, signal, r_min, r_max)
    elif rule == "twostage":
        ranks = _rule_twostage(profile, budget, r_min, r_max, gain_signal=signal, log=log_scores)
    elif rule == "rankgain":
        ranks = _rule_rankgain(profile, budget, r_min, r_max)
    elif rule == "random":
        ranks = _rule_random(profile, budget, r_min, r_max, seed)
    else:  # layerselect
        unfrozen, used = _rule_layerselect(profile, budget, signal)
        return AllocationPlan(
            ranks={m.name: 0 for m in profile.modules},
            budget=budget,
            budget_used=used,
            rule=rule,
            signal=signal,
            unfrozen=unfrozen,
            meta={"r_min": r_min, "r_max": r_max, "log_scores": log_scores, "seed": seed},
        )

    return AllocationPlan(
        ranks=ranks,
        budget=budget,
        budget_used=plan_cost(profile, ranks),
        rule=rule,
        signal=signal,
        unfrozen=unfrozen,
        meta={"r_min": r_min, "r_max": r_max, "log_scores": log_scores, "seed": seed},
    )


def permute_ranks(
    plan: AllocationPlan,
    profile: CurvatureProfile,
    *,
    seed: int = 0,
    within_cost_class: bool = True,
) -> AllocationPlan:
    """Shuffle ranks within equal-cost classes to isolate placement value."""
    rng = random.Random(seed)
    classes: dict[int, list[str]] = {}
    for mod in profile.modules:
        key = _cost(mod) if within_cost_class else 0
        classes.setdefault(key, []).append(mod.name)

    ranks = dict(plan.ranks)
    permuted = 0
    for names in classes.values():
        names = sorted(names)
        if len(names) < 2:
            continue
        vals = [plan.ranks[n] for n in names]
        rng.shuffle(vals)
        for n, v in zip(names, vals, strict=True):
            ranks[n] = v
        permuted += len(names)

    return AllocationPlan(
        ranks=ranks,
        budget=plan.budget,
        budget_used=plan_cost(profile, ranks),
        rule=f"{plan.rule}+permuted",
        signal=plan.signal,
        meta={
            **plan.meta,
            "permute_seed": seed,
            "permuted_fraction": permuted / max(len(ranks), 1),
        },
    )


def budget_fractions(base: int, fractions: Iterable[float] = (1.0, 0.5, 0.25)) -> list[int]:
    return [int(round(base * f)) for f in fractions]


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Return Spearman's rank correlation with average ranks for ties."""
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("need two equal-length sequences of length >= 2")

    def rank(xs: Sequence[float]) -> list[float]:
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        r = [0.0] * len(xs)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    ra, rb = rank(a), rank(b)
    n = len(ra)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    va = math.sqrt(sum((x - ma) ** 2 for x in ra))
    vb = math.sqrt(sum((y - mb) ** 2 for y in rb))
    return cov / (va * vb) if va > 0 and vb > 0 else 0.0
