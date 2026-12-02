# Pooled four-category analysis

This exploratory replication pools the original Science and Technology,
Economics, Politics, and Climate and Weather cohorts. It repeats R1-R5 using the
unchanged models, calendar splits, within-category top-volume deciles, quote
filters, and event-balanced evaluation. It does not include volatility forecasting.

Read [the full report](report.html), [compact figure](figs/pooled-summary.pdf),
[initial protocol](protocol.json), and [secondary diagnostic extension](diagnostic-extension.json).

## Findings

- **Outcomes:** 438 test events / 711 contracts. Chronos-2 minus current price at
  75% life is -0.46 Brier points, 95% CI [-1.14, +0.21], Holm3 p = .274.
  There is no supported primary advantage. Equal category weighting reverses
  the small gain. Climate and Weather contributes 77% of test events.
- **Future-price distributions:** GBC has +5.3% CRPS skill at 20 steps, event-level
  Holm24 p = .009. It loses corrected support with series/week clustering and
  equal category weights. Its one- and five-step forecasts are worse.
- **Future-price drift:** TabPFN-TS has a positive 20-step regression slope of
  0.50, CI [0.24, 0.76]. Holm24 p = .0044, .0082, and .0317 under event, series,
  and settlement-week clustering. Equal-category and no-Climate results lose
  corrected support. This is an exploratory association, not proof of lower
  point-forecast MSE/MAE than no change or of profitable trading.

The original category test sets had already been examined. Pooling and the
reported corrections do not turn these into new confirmatory observations.
Keep the category breakdown when presenting the pooled result.

## Reproduce

From `prediction-markets-tsfm`, with the existing analysis dependencies:

```sh
python scripts/pooled_analysis.py
python scripts/verify_pooled.py
python scripts/pooled_report.py
```

Use `--root /path/to/new-output` with each command for an independent run.
The source is `codex/multi-category-results` at
`f09ace9aaf46d714072c0ef941684b3689f23a14`, plus these three scripts and this study.

Pooling uses raw saved contract forecasts because the original models process
contracts independently. It recomputes foundation-model selection and all
calibration maps using pooled validation data. GBC retains the original
synthetic checkpoint. No model is trained on test contracts or a concatenated
cross-market history. To regenerate the input forecasts, use the original
per-category replication commands documented in the main README.

The analysis imports the unchanged `marketstudy.evaluate` and `marketstudy.figures`
implementations. It verifies the original source lock, source data/forecast hashes,
disjoint categories, paired forecasts, whole-event splits, and chronology.
The verification script independently checks the arithmetic and confirms that
flipping held-out outcomes cannot affect model selection or calibration.

The main C1-C3 family retains its original Holm3 correction and 2,000 event
bootstrap draws. Diagnostic intervals use 9,999 seeded draws. Equal-category
event intervals use stratified resampling and a stratified variance estimate
with Satterthwaite degrees of freedom. Series/week intervals resample whole
clusters while retaining the weighted event estimand. Drift diagnostics retain
the original weighted regression with cluster sandwich uncertainty. Holm24
is applied within each diagnostic specification; it does not cover the earlier
exploratory search history. All intervals are pointwise.

The pooled `data/` and `results/outcomes-*.csv.gz` / `prices-*.csv.gz` files are
derived copies of existing repository inputs. They can be rebuilt with the
commands above. `results/` contains all original R1-R5 outputs, pooled calibration
coefficients, event losses, category counts, and every reported sensitivity.
`figs/` contains vector PDFs and 300-dpi PNGs of all original figures and the
compact pooling summary. `logs/` contains provenance and verification records.
