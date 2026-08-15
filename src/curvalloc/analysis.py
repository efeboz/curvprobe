"""Paired-seed analysis of matched-budget runs.

CoLA MCC has a seed-to-seed spread of several points, comfortably larger than the
effect P3 predicts. Pairing -- same seed means the same initialisation and the
same data order for every method -- removes that shared variance, which buys far
more statistical power than adding seeds. These helpers therefore report *paired
per-seed deltas*, never two independent means.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

__all__ = ["PairedComparison", "paired_deltas", "bootstrap_ci", "p1_check"]


def p1_check(profile, *, a: str = "gradnorm", b: str = "ggn", kill: float = 0.95) -> dict:
    """Prediction P1: does the second-order signal rank modules differently at all?

    ``rho > kill`` means one backward pass already contains everything the
    second-order apparatus would add, and the honest move is to write that up
    rather than spend the allocation experiments. Reported at every profiling
    stage so the gate cannot be quietly skipped.
    """
    from .allocate import spearman

    rho = spearman(list(profile.vector(a).values()), list(profile.vector(b).values()))
    return {
        "signals": (a, b),
        "spearman": rho,
        "kill_threshold": kill,
        "killed": rho > kill,
        "in_predicted_range": 0.5 <= rho <= 0.8,
    }


@dataclass
class PairedComparison:
    """One arm against the baseline, over the seeds both of them ran."""

    arm: str
    baseline: str
    n_pairs: int
    deltas: list[float] = field(default_factory=list)

    @property
    def mean(self) -> float:
        return sum(self.deltas) / self.n_pairs if self.n_pairs else float("nan")

    @property
    def std(self) -> float:
        if self.n_pairs < 2:
            return float("nan")
        mu = self.mean
        return (sum((d - mu) ** 2 for d in self.deltas) / (self.n_pairs - 1)) ** 0.5

    @property
    def sem(self) -> float:
        return self.std / math.sqrt(self.n_pairs) if self.n_pairs > 1 else float("nan")

    @property
    def t_statistic(self) -> float:
        """Paired t on the deltas. Reported as an effect-size aid, not a p-value:
        with 8 seeds the normality assumption is not worth defending."""
        return self.mean / self.sem if self.sem and self.sem > 0 else float("nan")

    @property
    def wins(self) -> int:
        """Sign test count -- distribution-free and the honest headline at n=8."""
        return sum(d > 0 for d in self.deltas)

    def summary(self) -> str:
        return (
            f"{self.arm} vs {self.baseline}: {self.mean:+.4f} ± {self.sem:.4f} "
            f"(n={self.n_pairs}, wins {self.wins}/{self.n_pairs}, t={self.t_statistic:.2f})"
        )


def paired_deltas(
    runs: Sequence[dict],
    *,
    baseline: str = "uniform",
    metric: str = "final_metric",
    arm_key: str = "rule",
    seed_key: str = "seed",
    group_keys: Sequence[str] = ("budget_frac",),
) -> dict[tuple, list[PairedComparison]]:
    """Group runs by ``group_keys``, then compare each arm to ``baseline`` by seed.

    Seeds present for one arm but not the other are dropped rather than averaged
    around: an unpaired seed would silently reintroduce the between-seed variance
    the pairing exists to remove.
    """
    grouped: dict[tuple, dict[str, dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    for r in runs:
        key = tuple(r[k] for k in group_keys)
        grouped[key][r[arm_key]][r[seed_key]] = float(r[metric])

    out: dict[tuple, list[PairedComparison]] = {}
    for key, arms in sorted(grouped.items()):
        if baseline not in arms:
            continue
        base = arms[baseline]
        comparisons = []
        for arm, by_seed in sorted(arms.items()):
            if arm == baseline:
                continue
            shared = sorted(set(by_seed) & set(base))
            comparisons.append(
                PairedComparison(
                    arm=arm, baseline=baseline, n_pairs=len(shared),
                    deltas=[by_seed[s] - base[s] for s in shared],
                )
            )
        out[key] = comparisons
    return out


def bootstrap_ci(
    values: Sequence[float], *, level: float = 0.95, n_resamples: int = 10_000, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean -- no normality assumption at n=8."""
    import random

    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = sorted(
        sum(rng.choice(values) for _ in range(n)) / n for _ in range(n_resamples)
    )
    lo = means[int((1 - level) / 2 * n_resamples)]
    hi = means[min(int((1 + level) / 2 * n_resamples), n_resamples - 1)]
    return (lo, hi)
