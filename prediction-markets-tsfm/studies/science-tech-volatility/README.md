# Science and Technology: forecasting realized price variance

**A third forecasting task, separate from event outcomes and future-price
distributions.** The full original model families give no supported primary
six-hour QLIKE improvement after correction. Some squared-error gains depend on
the reference forecast. This extension is exploratory, on an already inspected
cohort.

- [Complete illustrated report](report.html)
- [All models and horizons](figs/selected-results.pdf)
- [Benchmark comparison](figs/benchmark-comparison.pdf)
- [Raw versus recalibrated forecasts](figs/calibration-shift.pdf)
- [Combined presentation](../../slides/multicategory-presentation.pdf), new PDF
  page 21, immediately after the original R5 results
- [Full score ledger](results/all-scores.csv) and
  [paired comparisons](results/selected-comparisons.csv)

## Target and sample

At the last completed exchange hour before the original 75%-scheduled-life
origin, forecast

`RV(H) = sum((mid[t+j] - mid[t+j-1])**2, j=1,...,H)`.

The primary horizon is **6 hours**. Secondary horizons are **12 and 24 hours**.
Units are squared probabilities, not percentages, log returns or annualized
standard deviations. This measures observed hourly quote variability, including
quote noise. It misses movements inside the hour.

The Science and Technology cohort, lifetime-volume top-decile rule, settlement
window and whole-event temporal splits are inherited from the original study.
No other category is included here. Each model uses the same scored rows.

| Horizon | Train events/contracts | Validation events/contracts | Test events/contracts |
| --- | --- | --- | --- |
| 6 hours, primary | 21 / 37 | 13 / 16 | 33 / 54 |
| 12 hours | 20 / 35 | 9 / 12 | 26 / 45 |
| 24 hours | 14 / 20 | 6 / 9 | 22 / 34 |

The initial availability inspection chose six hours as primary before the first
volatility model comparisons: 24-hour windows leave only six validation events.
Every target requires all hourly increments to be observed. Historical input
requires at least 12 complete three-hour variance blocks, including eight of the
last 24 blocks, and a valid origin midpoint. Missing blocks remain missing.
Valid quotes have `0 < bid <= ask < 1`. Every scored target ends before actual
close and before scheduled maturity. Eligibility conditions on future quote
availability and therefore describes a retrospective complete-window sample.

## Model correspondence with the original presentation

| Original model role | Volatility implementation |
| --- | --- |
| Market | Historical realized-variance forecast. Validation selects EWMA with a 48-hour half-life from seven simple controls. Raw forecast remains reported. |
| Recalibrated Market | The selected EWMA multiplied by a scalar fitted on validation six-hour QLIKE. This is the primary comparator. |
| Brownian | Original probit belief filter and 0.8 information rate per scheduled lifetime, generalized to irregular observation times. Integrates joint future hourly quote paths to obtain expected RV. |
| Chronos-2 | Same pinned checkpoint, newly applied to past three-hour RV blocks, with past spread, volume, price uncertainty and known time remaining. |
| TabPFN-TS | Same pinned v2 checkpoint and time-series feature approach, newly applied to three-hour RV blocks and known clock features. |
| GBC | Original eight-patch, 16-dimensional transformer architecture and simulation prior, retrained for a direct realized-variance target. Separate `gbc-volatility.pt` checkpoint. |

The Brownian and GBC inputs are their native price histories, cut off strictly at
the hourly origin. Leading missing quotes are removed and interior gaps are
forward-filled as in the original pipeline. The actual origin-hour quote is
appended when needed. The foundation models use at most 96 past RV blocks.
Models use the same targets and information cutoff, but different input
representations. Neither saved price forecasts nor their marginal widths are
recycled as volatility predictions.

Brownian draws 4,096 antithetic **joint** paths, sharing the filtered latent state
and Brownian increments through time. Future observation-noise standard deviation
is held at `max(0.005, origin_spread/sqrt(12))`, matching the original filter's
quote-noise rule. The first squared increment starts at the observed origin
midquote. The saved Monte Carlo standard errors account for antithetic pairs.
These are simulation errors, separate from event-sampling uncertainty.

GBC trains on **1,000,000** synthetic paths, seed 41916, batch size 512, AdamW
learning rate .002 and clipped gradients. The original prior draws the information
clock exponent uniformly from [.65, 1.6], residual terminal variance from
[.03, .55], and the original lognormal spread/noise process. It observes 76 prefix
quotes followed by hourly future quotes. The duration prior is log-uniform from
`max(48, 4*H+4)` to 17,520 hours; origin fraction is uniform on [.74, .75]. These
fixed priors use no actual outcome or RV labels. The condition vector contains
origin fraction, horizon/lifetime, log(lifetime hours)/10 and the quantile's probit.
The target is `log1p(RV / .001)`. Thus both hourly scale and number of future
observations are identified. The original outcome GBC checkpoint is untouched.

Both foundation models have two fixed input transforms: variance divided by its
available-prefix mean, or log1p of that value. The past-mean floor is 1e-6.
Validation selected raw-scaled input for Chronos and log input for TabPFN. Each
method emits 21 quantiles (.01, .05, .10, ..., .95, .99). Inverse-transformed
nonnegative quantiles are integrated with constant tails to obtain expected RV.
Foundation block **means** are summed across the horizon; marginal quantiles are
never summed to claim an aggregate predictive interval. GBC emits direct
whole-horizon RV quantiles. Both approximations can miss tail mass beyond .99.

## Benchmarks, calibration and scoring

The seven market controls are training mean, last complete block, trailing 12h
mean, trailing 48h mean, EWMA with half-life 12h, EWMA with half-life 48h, and
current-price uncertainty `p*(1-p)` multiplied by a coefficient fitted on training
events. A wholly missing trailing window falls back to the available-prefix mean.
The training level fits use overlapping windows within training events, with
contracts balanced within events. Their full window ledger is saved.

Each forecast receives the same validation-only multiplier:
`clip(event_weighted_mean(realized_RV / raw_prediction), .1, 10)` at six hours.
This is the unconstrained QLIKE scale estimate, clipped to the stated range.
The same multiplier applies at all horizons, with predictions floored at 1e-8
after multiplication. The floor can prevent the closed-form scale from being the
exact constrained optimum. All raw scores and every candidate remain visible.
No calibration is fitted on test.

- Primary loss: `QLIKE = log(predicted_RV) + realized_RV/predicted_RV`.
- Secondary loss: squared error of the **variance** forecast.
- Average contracts within each event, then average events equally.
- Positive QLIKE gain is benchmark loss minus model loss. Do not express it as
  a percentage: the loss can be negative.
- MSE reduction is `1 - model_MSE/benchmark_MSE`.
- Pointwise 95% paired event-bootstrap intervals use 9,999 draws, seed 41916.
- Two-sided cluster t tests use event, series and settlement-week dependence
  separately. Holm12 covers four families and three horizons within each loss;
  joint Holm24 also covers both losses. Bootstrap intervals are not simultaneous
  intervals and need not agree with the corrected t tests.

[Patton (2011)](https://public.econ.duke.edu/~ap172/Patton_vol_proxies_JoE_2011.pdf)
discusses QLIKE and MSE in volatility forecast evaluation. Here the observable RV
itself is the target; we do not assert that it is an unbiased latent-variance proxy.

## What the results support

All four models fail to establish the primary six-hour QLIKE improvement after
Holm12 correction. GBC has a positive six-hour pointwise bootstrap interval, but
its corrected t-test p-value is 1.0. This is an uncertain, heavy-tailed comparison.

TabPFN reduces MSE by **7.2%, 9.1% and 13.7%** versus the selected calibrated EWMA.
The 12-hour secondary MSE result has event-level Holm12 p = **.0407**, but it does
not survive the joint metric correction or series/week sensitivity. A simple
48-hour rolling variance has larger descriptive reductions of **11.8%, 18.3% and
27.6%**. The benchmark sensitivity ledger includes all seven controls for all four
models, in both raw and calibrated versions.

The six-hour event-mean target is **48.1 times higher in test than validation**.
Validation prefers downward scaling, which worsens test QLIKE for all displayed
methods. A gain against the scaled EWMA is not proof of beating raw market
volatility. This extension does not change the conclusions about settlement
outcomes or future-price distributions.

## Exploratory history and scope

The initial direct-volatility task covered Chronos, TabPFN and an exploratory HAR
regression. Its [protocol](provenance/initial-protocol.json) and
[frozen choices](provenance/initial-selection.json) are archived. The present
extension adds Brownian and GBC to match the requested original presentation
models and excludes HAR from the presentation model set. Existing foundation
transform choices, benchmark selection and calibration factors are enforced
unchanged. The extension's fixed specification is in [protocol.json](protocol.json).

The initial volatility test results had already been inspected when this extension
was requested. The new comparison is consequently **not independent confirmation**.
Holm12/24 describe this requested family and do not account for the entire earlier
exploratory search. No new category or test-result-based slice is introduced.

## Reproduce

Run inside `prediction-markets-tsfm/` using the repository requirements. The light
requirements rebuild saved statistics, data audits and figures without torch.

```sh
python -m volatilitystudy --reports-only
python scripts/multicategory_presentation.py
# Equivalent:
make report-volatility
```

For a clean independent offline rebuild:

```sh
python -m volatilitystudy --reports-only --out /path/to/check/results \
    --figure-root /path/to/check/presentation-figures
```

Full reproduction uses `requirements-models.txt` and the same pinned foundation
weight files as the original pipeline. `--weights` points to a directory containing
`chronos/config.json`, `chronos/model.safetensors`, and
`tabpfn-v2-regressor-2noar4o2.ckpt`. The command verifies their hashes. See the
[project instructions](../../README.md) for weight acquisition.

```sh
python -m volatilitystudy --weights /path/to/weights
```

This rebuilds targets, reruns both foundation models on RV, refits training-only
benchmark levels, retrains volatility GBC, generates Brownian/GBC forecasts,
recomputes comparisons, checks source arithmetic and future-data independence,
and rebuilds figures/report. Existing frozen choices must still match. The
original outcomes, price forecasts, category studies and original GBC checkpoint
are not modified.

Code lives in [`volatilitystudy/`](../../volatilitystudy/): data construction,
market controls, foundation inference, structural models, evaluation, sensitivity,
audits and report rendering have separate modules. Original model architecture
and price encoder are imported rather than copied. The output
[manifest](provenance/manifest.json) records source, input and result hashes.

An [independent full rerun](provenance/reproduction-verification.json) reproduced
all 21 CSV result files within 1e-12, all 774 history arrays, the frozen validation
choices, and the exact GBC checkpoint bytes. The structural audit independently
checks causal inputs, joint-path RV arithmetic and future-data perturbations.
Saved [foundation inference checks](results/inference-audit.json) include the
same future-data corruption check. To compare another full run:

```sh
python -m volatilitystudy.verify_reproduction --reproduced /path/to/check/results
```
