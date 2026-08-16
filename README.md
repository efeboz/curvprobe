# curvalloc

[![CI](https://github.com/efeboz/curvprobe/actions/workflows/ci.yml/badge.svg)](https://github.com/efeboz/curvprobe/actions/workflows/ci.yml)

Verified curvature profiling and budget allocation for parameter-efficient fine-tuning.

`curvalloc` probes a frozen model with matrix-free Hessian, generalized Gauss--Newton
(GGN), Lanczos, Hutchinson, and K-FAC estimators. The resulting per-module profile can
then allocate a fixed trainable-parameter budget across heterogeneous LoRA ranks.

The project is primarily a **verified research instrument**, not a claim that curvature
allocation always improves LoRA. Every estimator is checked against an exact or
independent numerical reference on small models, and the main DistilBERT experiment
produced a controlled negative result.

## Main result

The corrected experiment compares three matched-budget arms on DistilBERT/CoLA:

- uniform rank-2 LoRA at one quarter of the rank-8 budget;
- `rankgain`, which allocates rank using gradient-aligned K-FAC gains;
- the same `rankgain` rank multiset assigned using a fixed permutation.

All arms share the same profiled checkpoint, data split, parameter budget, validation
set, and per-seed training randomness. Results use eight paired seeds and full CoLA
validation.

| paired comparison | mean MCC difference | bootstrap 95% CI | wins |
|---|---:|---:|---:|
| `rankgain - uniform` | -0.0086 | [-0.0155, -0.0019] | 2/8 |
| `rankgain - permuted` | +0.0051 | [-0.0032, +0.0151] | 5/8 |
| `permuted - uniform` | -0.0137 | [-0.0234, -0.0038] | 1/8 |

The decision threshold was +0.015 for both `rankgain - uniform` and
`rankgain - permuted`; neither clause passed. The profile may contain weak placement
information, but at this budget it does not compensate for the loss of broad module
coverage. The complete scores and protocol are in
[`results/cola_p3b.json`](results/cola_p3b.json).

This result is intentionally narrow. Uniform B/4 reached 0.3433 MCC for the calibration
seed against a full-fine-tuning mean of 0.3545, so lower budgets and additional tasks are
needed before drawing a broad conclusion about curvature-guided allocation.

## Method

Sensitivity alone is not adaptation value. A high-curvature direction with no gradient
cannot reduce the loss. `rankgain` instead solves the rank-constrained local K-FAC
quadratic.

For a weight gradient `G` and damped K-FAC factors `A_d` and `B_d`, define

```text
M = B_d^(-1/2) G A_d^(-1/2).
```

Multiplication by invertible factors preserves rank, so the optimal rank-`r` local update
is determined by the truncated SVD of `M`. The marginal predicted gain of rank `i` is

```text
gain_i = 0.5 * sigma_i(M)^2.
```

`rankgain` spends these marginal gains with a global value-per-parameter knapsack. One
LoRA rank on a `d_out x d_in` matrix costs `d_in + d_out` trainable parameters, so plans
with different rank distributions remain budget matched.

The implementation also provides:

| signal | estimate |
|---|---|
| `gradnorm` | squared block gradient norm |
| `fisher` | empirical Fisher trace |
| `htrace`, `hdiag` | Hutchinson Hessian estimates |
| `ggn` | Hutchinson GGN trace |
| `lanczos` | leading block-Hessian Ritz values |
| `newton` | damped block Newton decrement via Golub--Meurant quadrature |
| `kfac` | K-FAC trace and curvature spectrum |
| `kfac_gain` | rank-constrained marginal gains used by `rankgain` |

Allocation rules include `uniform`, `prop`, `topmass`, `rankgain`, `layerselect`, and
matched random or permutation controls. The earlier `twostage` rule remains available
only for legacy reproduction; it combines module-level Newton gain with a raw curvature
spectrum and is not the recommended allocator.

## Verification

The fast test suite checks:

- Hessian-vector and GGN-vector products against known quadratic and dense references;
- agreement between forward-over-reverse and double-backward implementations;
- Hutchinson estimates against dense traces and their reported sampling error;
- Lanczos Ritz values against exact eigenvalues;
- Golub--Meurant gains against explicit damped linear solves;
- K-FAC scaling against per-example gradients;
- `kfac_gain` against the exact optimum of a rank-constrained Kronecker quadratic;
- finite-difference and complex-step derivatives as independent autograd checks;
- exact allocation budgets, nested LoRA initialization, rank-stable scaling, caching,
  paired-seed analysis, and deterministic training.

```text
168 passed
```

## Installation

Python 3.10 or newer is required.

```bash
git clone https://github.com/efeboz/curvprobe.git
cd curvprobe
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e '.[dev]'
```

Install the DistilBERT case-study dependencies with:

```bash
python3 -m pip install -e '.[cs2,dev]'
```

## Library example

```python
from curvalloc import ProbeTask, allocate, inject_lora, profile_model, uniform_budget

task = ProbeTask(
    outputs=lambda model, batch: model(batch["x"]).logits,
    criterion=loss_fn,
)

profile = profile_model(
    model,
    task,
    probe_batches,
    signals=("gradnorm", "kfac_gain"),
)
budget = uniform_budget(profile, rank=8)
plan = allocate(profile, budget=budget, rule="rankgain", signal="kfac_gain")
model = inject_lora(model, plan, scaling_mode="rank_stable")
```

Profiling is performed with respect to the pretrained weights, before LoRA injection.
At the usual zero-output LoRA initialization, curvature with respect to both adapter
factors is degenerate.

## Running the tests

```bash
pytest -q
ruff check .
```

CI runs the non-slow tests on Python 3.11 and 3.12. Dense verification tests are marked
`slow` where appropriate:

```bash
pytest -q -m 'not slow'
```

## Running the CoLA experiment

The scripts write checkpoints to `runs/` and profiles to `profiles/`; both directories
are ignored by Git.

### Generated artifacts and disk use

Nothing under `runs/` or `profiles/` is required to install the package or run the test
suite. These directories contain reproducible caches and experiment outputs, not source
data. On the first CoLA run, Hugging Face downloads DistilBERT, its tokenizer, and GLUE
to its normal user cache. The runner then creates:

| path | contents | generated by |
|---|---|---|
| `runs/cs2/head/*.pt` | shared head-probed model checkpoint | `run.py`, `calibrate.py` |
| `profiles/cs2/*.json` | curvature profile keyed by checkpoint and settings | `run.py`, `calibrate.py` |
| `runs/cs2/cola/*.json*` | raw per-seed metrics and summaries | training commands |
| `runs/cs1/pretrain/*.pt` | synthetic-task pretrained models | the case-study 1 runner |

The removed 2.5 GB was mostly ten full DistilBERT state dictionaries produced by the
old per-seed and smoke-test protocols. The corrected paired protocol deliberately uses
one shared head checkpoint, so restoring those legacy copies would waste space and
reintroduce the protocol mismatch. A corrected cache is roughly one model checkpoint,
plus small profile and metric files.

No separate artifact download is needed. To regenerate only the shared CoLA checkpoint:

```bash
python3 case_studies/cs2_distilbert/run.py \
  --task cola \
  --stage head \
  --train-subset 2048 \
  --max-length 64 \
  --batch-size 16 \
  --head-steps 300 \
  --head-seed 0 \
  --data-seed 0
```

To build the matching corrected curvature profile without fine-tuning:

```bash
python3 case_studies/cs2_distilbert/run.py \
  --task cola \
  --stage profile \
  --signals gradnorm kfac kfac_gain \
  --train-subset 2048 \
  --max-length 64 \
  --batch-size 16 \
  --head-steps 300 \
  --head-seed 0 \
  --data-seed 0 \
  --profile-seed 0 \
  --probe-examples 512 \
  --n-probes 16
```

Both commands reuse compatible files when they already exist. Add `--force-head` or
`--force-profile` to rebuild a cache. The full reproduction below also creates these
artifacts automatically, so do not run the cache-only commands first unless you want to
prepare them separately.

Case study 1 similarly regenerates its pretrained checkpoint on demand:

```bash
python3 case_studies/cs1_algorithmic/train.py --stage pretrain
```

### Quick smoke test

This checks the full data, profiling, allocation, and fine-tuning path with deliberately
small settings:

```bash
python3 case_studies/cs2_distilbert/run.py \
  --task cola \
  --run-tag smoke \
  --alloc rankgain \
  --signal kfac_gain \
  --signals gradnorm kfac kfac_gain \
  --train-subset 512 \
  --eval-subset 128 \
  --max-length 32 \
  --batch-size 8 \
  --head-steps 20 \
  --probe-examples 32 \
  --n-probes 2 \
  --steps 10 \
  --eval-every 10 \
  --rank 8 \
  --budget-frac 0.25 \
  --ft-lr 1e-3 \
  --lora-scaling rank_stable
```

### Corrected eight-seed comparison

First establish the full-fine-tuning ceiling, calibrate the uniform LoRA learning rate,
and run paired uniform/`rankgain` arms:

```bash
python3 case_studies/cs2_distilbert/calibrate.py \
  --steps 300 \
  --seeds 8 \
  --budget-frac 0.25 \
  --train-subset 2048 \
  --max-length 64 \
  --batch-size 16 \
  --head-steps 300 \
  --lora-scaling rank_stable \
  --out runs/cs2/calibration_p3b.json
```

Then run the fixed-permutation control and build the aggregate result:

```bash
python3 case_studies/cs2_distilbert/sweep.py \
  --experiment P3b_control \
  --seeds 8 \
  --steps 300 \
  --ft-lr 1e-3 \
  --rank 8 \
  --train-subset 2048 \
  --max-length 64 \
  --batch-size 16 \
  --head-steps 300 \
  --probe-examples 512 \
  --lora-scaling rank_stable

python3 case_studies/cs2_distilbert/sweep.py --experiment P3b_result
```

Training seeds vary adapter initialization, dropout, and data order. The head checkpoint,
probe set, dataset subset, and permutation seed stay fixed across paired arms.

## Repository layout

```text
src/curvalloc/                 core operators, estimators, allocation, and LoRA
case_studies/cs1_algorithmic/  dense-verifiable synthetic tasks
case_studies/cs2_distilbert/   DistilBERT/GLUE calibration and experiment scripts
benchmarks/                    curvature-product cost benchmark
results/                       small curated result summaries
tests/                         numerical, protocol, and regression tests
```

Generated checkpoints, raw logs, profiles, and reports are excluded from version control.

## Limitations

- K-FAC is a block-diagonal approximation; `rankgain` is exact only for its local
  factored quadratic.
- A local predicted loss decrease need not predict the result of nonlinear optimization.
- The current public result covers one model, one task, and one moderate budget.
- Curvature profiling must be amortized over enough fine-tuning work to justify its cost.
- Full Newton profiling is expensive. A block shortlist is explicitly marked incomplete
  and cannot be used as a certified allocation profile.
