# ML Drift Detection Monitor

Reference-vs-current **data and model drift monitoring** in pure Python — standard library only, no scipy/numpy. Every statistic (PSI, Kolmogorov–Smirnov, Jensen–Shannon, chi-square) is implemented from scratch in [`ml_drift_monitor/stats.py`](ml_drift_monitor/stats.py), so it runs anywhere Python does, offline.

> **Honest labelling:** the bundled demo data is a seeded, fictional subscription dataset with deliberately injected drift. It exists to prove the detector works — it is not production data and no production usage is claimed.

## What it checks

| Signal | Applies to | Default warn / alert |
| --- | --- | --- |
| Population Stability Index (PSI) | numeric | 0.10 / 0.25 |
| Two-sample KS statistic | numeric | 0.10 / 0.20 |
| Mean shift (reference std devs) | numeric | 0.5 / 1.0 |
| Jensen–Shannon divergence | categorical | 0.05 / 0.15 |
| Chi-square statistic + p-value | categorical | reported |
| Total variation distance | categorical | reported |
| Cramér's V (effect size) | categorical | reported |
| Per-category share breakdown | categorical | largest shift noted |
| Missing-rate increase | all | +5 pts / +15 pts |
| Schema drift (missing/new columns, type changes) | all | warning |
| New / vanished categories | categorical | warning |

Each feature gets a severity (`ok` / `warn` / `alert`); the dataset verdict is `stable`, `warning`, or `drift`. Thresholds are configurable via the `Thresholds` dataclass.

## Architecture

```text
reference rows ─┐
                ├─► compare_datasets() ─► DriftReport ─► Markdown / JSON
current rows ───┘        │
                         ├─ schema checks (columns, types)
                         ├─ numeric: PSI (reference quantile bins), KS, mean shift
                         ├─ categorical: Jensen–Shannon, chi-square, new/vanished
                         └─ missing-rate deltas ─► severity per feature ─► verdict
```

- `ml_drift_monitor/stats.py` — statistics from scratch (quantiles, PSI, KS with correct tie handling, JS divergence, chi-square with unseen-category pooling, total variation, Cramér's V, chi-square p-values via a from-scratch incomplete gamma, per-category share breakdown).
- `ml_drift_monitor/monitor.py` — comparison engine, thresholds, severity roll-up.
- `ml_drift_monitor/windowed.py` — drift timeline over consecutive windows of current data (onset, streaks, sustained drift).
- `ml_drift_monitor/report.py` — Markdown and JSON renderers (single-batch and windowed).
- `ml_drift_monitor/sample.py` — seeded synthetic data generator with optional injected drift.
- `ml_drift_monitor/cli.py` — `demo` and `compare` commands; `--fail-on-drift` exits 2 for CI gating.

## Quickstart

```bash
git clone https://github.com/shashank-builds-ai/ml-drift-detection-monitor
cd ml-drift-detection-monitor

# Demo on synthetic data (no install needed)
python3 -m ml_drift_monitor.cli demo

# Compare your own CSVs
python3 -m ml_drift_monitor.cli compare reference.csv current.csv
python3 -m ml_drift_monitor.cli compare reference.csv current.csv \
    --format json --out report.json --fail-on-drift   # exit 2 on drift

# Tests
pip install pytest && python3 -m pytest -q
```

Python API:

```python
from ml_drift_monitor import compare_datasets, to_markdown

report = compare_datasets(reference_rows, current_rows)  # list[dict]
print(report.verdict, report.drifted_features)
print(to_markdown(report))
```

## Demo output

Actual output of `python3 -m ml_drift_monitor.cli demo --rows 1000` (seeded synthetic data; the second batch has injected age/income/plan/region/missingness shifts):

```text
## Same distribution (expect: stable)

✅ Verdict: stable (reference 1000 rows, current 1000 rows)

| age           | numeric     | ✅ ok    | psi=0.015, ks=0.035 |
| income        | numeric     | ✅ ok    | psi=0.031, ks=0.045 |
| plan          | categorical | ✅ ok    | jensen_shannon=0.000, total_variation=0.021, cramers_v=0.039 |
| region        | categorical | ✅ ok    | jensen_shannon=0.000, total_variation=0.015, cramers_v=0.021 |
| tenure_months | numeric     | ✅ ok    | psi=0.021, ks=0.051 |

## Injected drift (expect: drift)

🚨 Verdict: drift (reference 1000 rows, current 1000 rows)

| age           | numeric     | 🚨 alert | psi=2.361, ks=0.479 |
| income        | numeric     | 🚨 alert | psi=1.680, ks=0.550, missing 2.4% -> 12.8% |
| plan          | categorical | ⚠️ warn  | jensen_shannon=0.068, total_variation=0.301, cramers_v=0.574 | largest category shift: 'basic' 49.5% -> 19.4% (-30.1 pts) |
| region        | categorical | ⚠️ warn  | jensen_shannon=0.046, total_variation=0.126, cramers_v=1.000 | largest category shift: 'central' 0.0% -> 12.6% (+12.6 pts); new categories: central |
| tenure_months | numeric     | ✅ ok    | psi=0.017, ks=0.035 |
```

The untouched feature (`tenure_months`) stays `ok` — the monitor flags what actually moved, not everything.

## Which category moved? Categorical drift detail

JS divergence and chi-square say *that* a categorical feature moved; the
report also says *which* categories moved and how big the effect is.
Every categorical feature carries `total_variation` (share of rows that
would have to change category to match reference), `cramers_v` (effect
size in [0, 1], comparable across batch sizes — unlike the raw chi-square
statistic), `chi_square_p_value` with its degrees of freedom, and a
per-category `category_breakdown` in the JSON report, sorted by absolute
share movement with `new` / `vanished` / `present` status. The Markdown
report notes the largest shift, e.g. `largest category shift: 'basic'
49.5% -> 19.4% (-30.1 pts)`. Severity still comes from JS divergence and
new-category warnings; these are reported diagnostics, and a tiny p-value
on a huge batch should be read alongside Cramér's V.

```python
from ml_drift_monitor import category_breakdown, cramers_v, total_variation_distance

reference = ["basic"] * 70 + ["pro"] * 30
current = ["basic"] * 40 + ["pro"] * 40 + ["team"] * 20
print(total_variation_distance(reference, current))   # 0.3
print(cramers_v(reference, current))                  # effect size, 0..1
for row in category_breakdown(reference, current):    # largest move first
    print(row.category, row.status, f"{row.delta:+.0%}")
# basic present -30% / team new +20% / pro present +10%
```

## When did it drift? Windowed timeline

One batch comparison says *whether* the current data drifted, not
*when* it started or whether it was a one-off blip. `windowed_drift`
splits the current rows (in the order given — pass them time-ordered)
into consecutive windows, compares each against the same reference,
and summarises the timeline: per-window verdicts, first
warning/drift window, longest consecutive drift streak, whether
drift was sustained (`sustained_windows`, default 2, in a row — the
distinction worth paging on), and per-feature alert counts. A
trailing partial window under half the window size is merged into
the previous window rather than judged alone on noisy statistics;
its true row span is always reported.

```python
from ml_drift_monitor import sample, windowed_drift, windowed_to_markdown

reference = sample.generate(1000, seed=42)       # seeded synthetic demo data
current = (sample.generate(1000, seed=43)
           + sample.generate(1000, seed=44, drift=True))
report = windowed_drift(reference, current, window_size=500)
print(report.verdicts)            # ['stable', 'stable', 'drift', 'drift']
print(report.first_drift_window)  # 2
print(report.sustained_drift)     # True
print(windowed_to_markdown(report))
```

```bash
python3 -m ml_drift_monitor.cli compare reference.csv current.csv     --window-size 500 --format json --fail-on-drift
# exit 2 if any window drifted; sustained_drift in the report is the
# blip-vs-moved-distribution triage signal (--sustained-windows N)
```

## Tests

65 tests cover the statistics (including KS tie handling, JS bounds, total variation, Cramér's V, chi-square p-values against known critical values, and per-category breakdowns), severity roll-up, schema/type/missing-rate checks, custom thresholds (including rejection of inverted, negative, or non-finite cut-offs), report rendering, the windowed timeline (onset/streak/sustained drift, trailing-window merging, parameter validation), the seeded generator, and the CLI (demo, CSV compare, windowed compare, JSON output, `--fail-on-drift` exit code).

## Limitations

- Batch comparison (single or windowed timeline) only — no streaming ingestion or alert delivery (email/Slack); wire the JSON report or exit code into your own scheduler/CI. Windowed rows are taken in the order given, so time-ordering is the caller's job.
- Univariate checks per feature; no multivariate drift (e.g. classifier two-sample tests) or concept drift against labels.
- PSI bins come from reference quantiles; very small reference samples make bins and thresholds noisy — treat sub-~200-row comparisons as indicative.
- Thresholds are rules of thumb, not significance tests; tune them per feature via `Thresholds` for your domain.
- CSV input only in the CLI (the Python API accepts any `list[dict]`).

## License

MIT © 2026 Shashank Narayandas
