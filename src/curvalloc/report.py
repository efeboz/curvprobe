"""Self-contained HTML report: heatmap, signal agreement, budget curves, verification.

Everything is inlined (plotly.js included once), so the output file is the whole
deliverable -- no server, no assets directory, no CDN. Figures are built from the
same JSON records the experiments write, so the report can never disagree with
the runs it summarises.

    python -m curvalloc.report --profile profiles/cs1/*.json \\
        --runs runs/cs1/mod97_mul/*.json --out reports/cs1.html
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .allocate import spearman
from .profile import CurvatureProfile

__all__ = ["build_report", "signal_agreement", "z_scored_matrix"]

_CSS = """
:root { --bg:#ffffff; --fg:#16181d; --muted:#5c6370; --line:#e3e6ea; --accent:#2f6f9f; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#12141a; --fg:#e8eaee; --muted:#9aa3b2; --line:#2a2f3a; --accent:#6fb3e0; }
}
body { background:var(--bg); color:var(--fg); margin:0 auto; max-width:1100px;
       padding:2rem 1.25rem 4rem;
       font:15px/1.6 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
h1 { font-size:1.75rem; margin:0 0 .25rem; letter-spacing:-.01em; }
h2 { font-size:1.15rem; margin:2.5rem 0 .5rem; padding-bottom:.35rem;
     border-bottom:1px solid var(--line); }
p.lede { color:var(--muted); margin:.25rem 0 1.5rem; }
p.note { color:var(--muted); font-size:.9rem; margin:.4rem 0 1.2rem; }
table { border-collapse:collapse; width:100%; font-size:.9rem; margin:.5rem 0 1rem; }
th, td { text-align:left; padding:.4rem .6rem; border-bottom:1px solid var(--line); }
th { color:var(--muted); font-weight:600; }
td.num { text-align:right; font-variant-numeric:tabular-nums; }
.pass { color:#2e7d32; font-weight:600; } .fail { color:#c62828; font-weight:600; }
.meta { display:flex; flex-wrap:wrap; gap:.5rem 1.5rem; color:var(--muted); font-size:.85rem; }
.figure { overflow-x:auto; }
code { background:color-mix(in srgb, var(--fg) 8%, transparent); padding:.1em .35em;
       border-radius:3px; }
"""


def _plotly():
    try:
        import plotly.graph_objects as go
        import plotly.io as pio
    except ModuleNotFoundError as exc:  # pragma: no cover - optional extra
        raise ModuleNotFoundError(
            "report generation needs plotly: pip install 'curvalloc[report]'"
        ) from exc
    return go, pio


def _log_scale(values: Sequence[float], floor_rel: float = 1e-6) -> list[float]:
    """log of scores floored at ``floor_rel * max`` -- traces span decades and go negative."""
    hi = max(values, default=0.0)
    if hi <= 0:
        return [0.0 for _ in values]
    floor = hi * floor_rel
    return [math.log10(max(v, floor)) for v in values]


def z_scored_matrix(profile: CurvatureProfile, signals: Sequence[str]) -> list[list[float]]:
    """Per-signal z-scores of log values, so signals of different units are comparable.

    Z-scoring *within* a signal is deliberate: the heatmap is about which modules
    each signal singles out, not about absolute magnitudes, which differ by many
    orders of magnitude between e.g. ``gradnorm`` and ``kfac``.
    """
    rows: list[list[float]] = []
    for signal in signals:
        vals = _log_scale([m.scores[signal] for m in profile.modules])
        mu = sum(vals) / len(vals)
        sd = (sum((v - mu) ** 2 for v in vals) / max(len(vals) - 1, 1)) ** 0.5 or 1.0
        rows.append([(v - mu) / sd for v in vals])
    return rows


def signal_agreement(profile: CurvatureProfile, signals: Sequence[str]) -> list[list[float]]:
    """Spearman ρ between every pair of signal *rankings* -- the P1 statistic.

    Ranking agreement, not value agreement, is what allocation depends on. P1's
    kill criterion is ρ(gradnorm, ggn) > 0.95: at that point one backward pass
    already contains everything the second-order apparatus would add.
    """
    vecs = {s: [m.scores[s] for m in profile.modules] for s in signals}
    return [[spearman(vecs[a], vecs[b]) for b in signals] for a in signals]


# ---------------------------------------------------------------- figures


def _fig_heatmap(profile: CurvatureProfile, signals: Sequence[str]):
    go, _ = _plotly()
    z = z_scored_matrix(profile, signals)
    fig = go.Figure(
        go.Heatmap(
            z=z, x=profile.names, y=list(signals), colorscale="RdBu", reversescale=True,
            zmid=0.0, colorbar=dict(title="z(log score)"),
        )
    )
    fig.update_layout(
        title="Module sensitivity by signal", xaxis_title=None, yaxis_title=None,
        height=120 + 34 * len(signals), margin=dict(l=110, r=20, t=50, b=140),
    )
    fig.update_xaxes(tickangle=-60)
    return fig


def _fig_agreement(profile: CurvatureProfile, signals: Sequence[str]):
    go, _ = _plotly()
    rho = signal_agreement(profile, signals)
    fig = go.Figure(
        go.Heatmap(z=rho, x=list(signals), y=list(signals), colorscale="Viridis",
                   zmin=-1, zmax=1, text=[[f"{v:.2f}" for v in row] for row in rho],
                   texttemplate="%{text}", colorbar=dict(title="Spearman ρ"))
    )
    fig.update_layout(title="Signal ranking agreement", height=110 + 44 * len(signals),
                      margin=dict(l=110, r=20, t=50, b=60))
    return fig


def _fig_variance(stability: dict[str, list[tuple[int, float]]]):
    go, _ = _plotly()
    fig = go.Figure()
    for signal, points in sorted(stability.items()):
        xs, ys = zip(*sorted(points), strict=True)
        fig.add_trace(go.Scatter(x=list(xs), y=list(ys), mode="lines+markers", name=signal))
    fig.update_layout(
        title="Ranking stability vs. probe count",
        xaxis_title="n_probes", yaxis_title="Spearman ρ vs. reference", height=380,
        xaxis_type="log", yaxis_range=[0, 1.02], margin=dict(l=70, r=20, t=50, b=50),
    )
    return fig


def _fig_budget_curves(runs: Sequence[dict], metric: str = "final_accuracy"):
    go, _ = _plotly()
    grouped: dict[str, dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in runs:
        grouped[f"{r['rule']}/{r.get('signal', '-')}"][float(r["budget_frac"])].append(
            float(r[metric])
        )
    fig = go.Figure()
    for label, by_frac in sorted(grouped.items()):
        fracs = sorted(by_frac)
        mean = [sum(by_frac[f]) / len(by_frac[f]) for f in fracs]
        err = [
            (sum((v - m) ** 2 for v in by_frac[f]) / max(len(by_frac[f]) - 1, 1)) ** 0.5
            for f, m in zip(fracs, mean, strict=True)
        ]
        fig.add_trace(go.Scatter(
            x=fracs, y=mean, mode="lines+markers", name=label,
            error_y=dict(type="data", array=err, visible=True),
        ))
    fig.update_layout(
        title="Quality vs. budget (mean ± std over seeds)",
        xaxis_title="budget fraction of B", yaxis_title=metric, height=420,
        margin=dict(l=70, r=20, t=50, b=50),
    )
    return fig


# ------------------------------------------------------------------ tables


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]],
           numeric: frozenset[int] = frozenset()) -> str:
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(
            f'<td class="{"num" if i in numeric else ""}">{c}</td>' for i, c in enumerate(row)
        ) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _verification_table(results: Sequence[dict]) -> str:
    rows = [
        [
            r["name"],
            f"{r['value']:.3e}",
            f"{r['tolerance']:.1e}",
            f'<span class="{"pass" if r["value"] <= r["tolerance"] else "fail"}">'
            f'{"PASS" if r["value"] <= r["tolerance"] else "FAIL"}</span>',
        ]
        for r in results
    ]
    return _table(["check", "residual", "tolerance", ""], rows, numeric={1, 2})


def _amortisation_table(profile: CurvatureProfile, runs: Sequence[dict]) -> str:
    """Profiling must amortise: the target is <= 10% of one fine-tuning run."""
    probe_s = float(profile.meta.get("wall_clock_s", 0.0))
    rows = []
    for r in runs:
        train_s = float(r.get("train_seconds", 0.0))
        share = probe_s / train_s if train_s else float("nan")
        rows.append([r["run"], f"{probe_s:.1f}", f"{train_s:.1f}", f"{100 * share:.1f}%"])
    if not rows:
        rows = [["(no run timings recorded)", f"{probe_s:.1f}", "-", "-"]]
    return _table(["run", "profile (s)", "train (s)", "profile share"], rows, numeric={1, 2, 3})


# ------------------------------------------------------------------- build


def build_report(
    out: str | Path,
    *,
    profile: CurvatureProfile | None = None,
    runs: Sequence[dict] = (),
    verification: Sequence[dict] = (),
    stability: dict[str, list[tuple[int, float]]] | None = None,
    title: str = "curvalloc report",
    metric: str = "final_accuracy",
) -> Path:
    """Assemble the report; every section is skipped when its data is absent."""
    _, pio = _plotly()
    parts: list[str] = []
    first = True

    def add_fig(fig) -> None:
        nonlocal first
        parts.append(
            '<div class="figure">'
            + pio.to_html(fig, full_html=False, include_plotlyjs="inline" if first else False,
                          config={"displayModeBar": False})
            + "</div>"
        )
        first = False

    parts.append(f"<h1>{title}</h1>")
    if profile is not None:
        meta = profile.meta
        chips = [
            f"modules: {len(profile)}", f"n_probes: {meta.get('n_probes')}",
            f"probe examples: {meta.get('n_probe_examples')}",
            f"seed: {meta.get('seed')}", f"probe hash: <code>{meta.get('probe_hash')}</code>",
            f"mode: {meta.get('mode')}", f"torch {meta.get('torch')}",
        ]
        parts.append('<p class="lede">Curvature profile of the frozen pretrained model.</p>')
        parts.append('<div class="meta">' + "".join(f"<span>{c}</span>" for c in chips) + "</div>")

        signals = profile.signals()
        parts.append("<h2>Sensitivity heatmap</h2>")
        add_fig(_fig_heatmap(profile, signals))
        parts.append(
            '<p class="note">Z-scored within each signal: the question is which modules a '
            "signal singles out, not absolute magnitude (these differ by orders of magnitude "
            "between signals).</p>"
        )
        if len(signals) > 1:
            parts.append("<h2>Signal agreement (P1)</h2>")
            add_fig(_fig_agreement(profile, signals))
            parts.append(
                '<p class="note">Kill criterion: ρ(gradnorm, ggn) &gt; 0.95 means one backward '
                "pass already contains what the second-order apparatus would add.</p>"
            )

    if stability:
        parts.append("<h2>Estimator variance</h2>")
        add_fig(_fig_variance(stability))
        parts.append(
            '<p class="note">Allocation needs a stable <em>ranking</em>, not accurate values; '
            "the useful probe count is where these curves flatten.</p>"
        )

    if runs:
        parts.append("<h2>Budget vs. quality</h2>")
        add_fig(_fig_budget_curves(runs, metric))
        rows = [
            [r["run"], r["rule"], r.get("signal", "-"), r["budget_used"], f"{r[metric]:.4f}"]
            for r in sorted(runs, key=lambda r: (-float(r[metric]), r["run"]))
        ]
        parts.append(_table(["run", "rule", "signal", "budget used", metric], rows,
                            numeric={3, 4}))

    if verification:
        parts.append("<h2>Verification summary</h2>")
        parts.append(_verification_table(verification))

    if profile is not None:
        parts.append("<h2>Profiling cost</h2>")
        parts.append(_amortisation_table(profile, runs))

    html = (
        f"<!doctype html><html><head><meta charset='utf-8'>"
        f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{title}</title><style>{_CSS}</style></head><body>"
        + "".join(parts)
        + "</body></html>"
    )
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    return out


def main(argv: list[str] | None = None) -> Path:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", type=Path, default=None)
    p.add_argument("--runs", type=Path, nargs="*", default=[])
    p.add_argument("--verification", type=Path, default=None,
                   help="JSON list of {name, value, tolerance}")
    p.add_argument("--stability", type=Path, default=None,
                   help="JSON {signal: [[n_probes, rho], ...]}")
    p.add_argument("--metric", default="final_accuracy")
    p.add_argument("--title", default="curvalloc report")
    p.add_argument("--out", type=Path, default=Path("reports/report.html"))
    args = p.parse_args(argv)

    profile = CurvatureProfile.load(args.profile) if args.profile else None
    runs = [json.loads(f.read_text()) for f in args.runs]
    verification = json.loads(args.verification.read_text()) if args.verification else []
    stability = json.loads(args.stability.read_text()) if args.stability else None

    out = build_report(args.out, profile=profile, runs=runs, verification=verification,
                       stability=stability, title=args.title, metric=args.metric)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


if __name__ == "__main__":
    main()
