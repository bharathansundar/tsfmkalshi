# Presenter notes: Science and Technology with cross-category evidence

Budget: 24:40 of speaking cues, 20 seconds of transition cushion, then 5 minutes of questions (30 minutes total).

The PDF retains the original template's cover, authors, section layout and original question order. Three category comparisons and one Science/Tech volatility slide extend the main deck to 23 numbered slides (28 physical pages including the cover and roadmaps). The volatility slide follows R5 and uses the same four model families. There are no backup analyses or kitchen-sink challengers.

Rebuild from the repository's `prediction-markets-tsfm` directory with `python scripts/multicategory_presentation.py`. Values come from saved original-model results. The builder does not rerun statistical tests or select models.

## PDF page 1: Opening

Target: 20 seconds. Start around 0:00.

The current price already combines information from traders. We ask whether its history improves forecasts of settlement. Science and Technology is our main case, followed by three category replications.

Sources: slides/main-template.pdf.

## PDF page 2: Roadmap

Target: 10 seconds. Start around 0:20.

Explain the method once, then move from the main case to the cross-category comparison.

## PDF page 3: The question

Target: 50 seconds. Start around 0:30.

A contract pays one dollar if its event occurs. Clarify that we forecast probabilities, not trading profit. Additional categories broaden the evaluation without changing the models.

Sources: docs/methods.md.

## PDF page 4: Two tests

Target: 60 seconds. Start around 1:20.

Distinguish binary settlement prediction from the distribution of a future quote. A martingale fixes the conditional mean, not an entire predictive distribution. The CRPS reference adds the Brownian model's distributional assumptions.

Sources: docs/methods.md, Scores and uncertainty.

## PDF page 5: Research questions

Target: 30 seconds. Start around 2:20.

R2 is primary. Calibration, future-price forecasts and the simulation prior provide context. Cross-category replication repeats these questions.

Sources: results/comparisons.csv.

## PDF page 6: Main sample

Target: 55 seconds. Start around 2:50.

After all filters, Science and Technology has 135 contracts from 82 events, including 37 test events. The 10% rank is over lifetime contract volume before maturity and quote filters. Contracts within one event share information, so events are the inference unit.

Sources: results/sample-counts.csv; docs/methods.md.

## PDF page 7: Unusual time series

Target: 40 seconds. Start around 3:45.

Explain boundedness and resolution. Raw-scale intervals often violate probability boundaries; this motivates logits. The diagnostic plot is descriptive, not a formal test of a diffusion model.

Sources: figs/typical-paths.pdf; figs/increment-scale.pdf; results/selection.json.

## PDF page 8: Forecast clock

Target: 45 seconds. Start around 4:25.

Every prediction sees only the prefix available at its origin. Scheduled life gives a common clock. The primary forecast starts at 75%, with 50% and 90% as secondary origins.

Sources: study.toml; docs/methods.md.

## PDF page 9: Models transition

Target: 10 seconds. Start around 5:10.

Introduce the original model ladder.

## PDF page 10: Model ladder

Target: 45 seconds. Start around 5:20.

Market uses one quote. Recalibration learns a correction from validation outcomes. Brownian, foundation models and GBC use paths. Only the recalibration map learns from actual settlement labels in the original study.

Sources: docs/methods.md, Models.

## PDF page 11: Benchmarks

Target: 55 seconds. Start around 6:05.

Explain why raw price is a strong starting point and recalibrated price is a more demanding control for calibration. The Brownian filter uses spread as observation noise.

Sources: marketstudy/brownian.py; docs/methods.md.

## PDF page 12: Foundation models

Target: 60 seconds. Start around 7:00.

Chronos-2 uses past spread and log volume with time remaining. TabPFN-TS uses clock features and past prices as in-context examples. Both checkpoints stay frozen. Outcome probabilities integrate the last pre-resolution predictive distribution.

Sources: marketstudy/foundations.py; docs/methods.md.

## PDF page 13: Simulated prior

Target: 65 seconds. Start around 8:00.

GBC learns from one million simulated markets. Explain the prior, simulator and quantile network using the original diagram. We reuse exactly the same checkpoint across categories.

Sources: marketstudy/gbc.py; results/gbc.pt.

## PDF page 14: Evaluation

Target: 55 seconds. Start around 9:05.

Selection uses validation only. Test events are kept together and weighted equally. Primary comparisons are C1-C3, with a separate original Holm3 family and Holm9 for the three added categories. This extension was designed after seeing the reference results and is retrospective.

Sources: results/category-summary/category-comparisons.csv; study.toml.

## PDF page 15: Results transition

Target: 10 seconds. Start around 10:00.

All following R1-R5 pages show Science and Technology until the cross-category section.

## PDF page 16: R1 calibration

Target: 75 seconds. Start around 10:10.

At the primary origin, the calibration joint test is inconclusive. The unadjusted 90% diagnostic has p=.031, but avoid claiming a stable bias across origins. Limited validation and test events leave wide uncertainty.

Sources: results/mz-calibration.csv; figs/reliability-market.pdf.

## PDF page 17: R2 primary result

Target: 105 seconds. Start around 11:25.

Walk through the zero line and interval direction. Chronos was selected before test evaluation. Its primary difference is +0.21 Brier points, with a wide interval. TabPFN's better observed primary score is descriptive; choosing it after seeing test outcomes would alter the rule. The cross-origin test p=.528 is also inconclusive.

Sources: results/comparisons.csv; results/proper-scores.csv; results/selection.json.

## PDF page 18: R3 calibration versus history

Target: 85 seconds. Start around 13:10.

The Brownian model is the validation-selected path model. After both forecasts receive the validation calibration procedure, its gain is +0.41 Brier points with an interval including zero. The decomposition is descriptive; it does not identify a causal mechanism.

Sources: results/recalibration.csv; results/murphy.csv.

## PDF page 19: R4 future prices

Target: 70 seconds. Start around 14:35.

Science and Tech provides no clear foundation-model CRPS gain or directional drift result. One-step Chronos skill is -1.8%, CI -15.5% to 8.5%. Do not generalize this to every horizon in other categories. The null is a distributional benchmark, not a single flat-price forecast.

Sources: results/price-test.csv.

## PDF page 20: R5 prior versus scale

Target: 60 seconds. Start around 15:45.

GBC minus Chronos is -0.54 Brier points, with an interval from -2.86 to +1.75. This leaves both improvement and deterioration plausible. Simulation-specific assumptions limit what the comparison says about Bayesian methods generally.

Sources: results/comparisons.csv.

## PDF page 21: Science and Tech volatility

Target: 75 seconds. Start around 16:45.

This is a separate target: summed squared hourly midpoint changes. Six hours is primary; twelve and twenty-four hours are secondary. There are 33 primary test events and 54 contracts. Chronos-2 and TabPFN-TS forecast new realized-variance histories. Brownian simulates joint hourly quotes with spread noise. GBC retrains the original network on one million simulated paths for the variance target. These are new task forecasts, not uncertainty extracted from saved price forecasts. The reference is recent-market volatility, selected and scaled using validation only. Positive QLIKE gain favors the model. Pointwise bootstrap intervals and Holm12 paired t-tests can differ. No primary QLIKE gain passes Holm12; the smallest adjusted p is 0.981. Raw references and all horizons remain in the full results: calibration and the large validation-to-test variance shift limit a general superiority claim. The same cohort was already inspected, so this extension remains exploratory rather than an independent confirmation.

Sources: studies/science-tech-volatility/protocol.json; studies/science-tech-volatility/results/selected-comparisons.csv; studies/science-tech-volatility/results/all-scores.csv; figs/science-tech-volatility/slide-summary.pdf.

## PDF page 22: Category support

Target: 45 seconds. Start around 18:00.

Keep the axes on event counts. Climate dominates sample size but is not pooled with the smaller categories. Same methods do not guarantee identical populations. Elections and World could not support the unchanged filters; Commodities was deferred for acquisition cost before model comparisons.

Sources: figs/multicategory/test-samples.csv; docs/provenance/category-selection.md.

## PDF page 23: Cross-category primary result

Target: 100 seconds. Start around 18:45.

Start at Science and Tech, then compare the three replication intervals. Climate's unadjusted interval excludes zero, but its adjusted p=.283 does not support a family-wide claim of improvement. Intervals are pointwise while the displayed p-values adjust the declared families. We did not test whether category effects differ.

Sources: figs/multicategory/headline-comparisons.csv.

## PDF page 24: Climate and calibration

Target: 100 seconds. Start around 20:25.

The observed Brier scores are .235892 for price, .227302 for Chronos and .209089 for recalibrated price. Relative reductions are 3.6% and 11.4%. The supported headline test is raw Chronos versus recalibrated price: +1.82 Brier points, CI +0.64 to +2.95, Holm9 p=.0254. Recalibrated versus raw price is outside that headline family. R3 gives both forecasts their own validation recalibration: Chronos' remaining gain is +0.16 Brier points, CI -0.28 to +0.63. This is the more direct control for calibration, and does not establish added history value.

Sources: figs/multicategory/climate-calibration.csv; results/category-summary/category-comparisons.csv; studies/climate-and-weather/results/recalibration.csv.

## PDF page 25: Conclusions transition

Target: 10 seconds. Start around 22:05.

Return to the four original research questions and distinguish the added volatility task.

## PDF page 26: Limits

Target: 65 seconds. Start around 22:15.

Point to the sample and design limitations that constrain generalization. Inconclusive is not equivalent. Lifetime-volume selection is retrospective. The secondary Climate one-step sample is only five events. Fees and risk premia matter for any trading interpretation.

Sources: docs/methods.md; studies/climate-and-weather/results/price-test.csv.

## PDF page 27: Four answers

Target: 80 seconds. Start around 23:20.

The main contribution is a disciplined benchmark comparison across settings. Calibration can matter, but the selected foundation model did not establish a robust settlement advantage. No corrected GBC advantage appears either. Price-path results vary by horizon and category; secondary unadjusted signals do not overturn the primary outcome result.

Sources: results/comparisons.csv; results/category-summary/category-comparisons.csv; studies/*/results/price-test.csv.

## PDF page 28: Questions

Target: 0 seconds. Start around 24:40.

Reserve five minutes for questions. Keep the per-category full decks and saved tables available for reference; they are not appended as backup slides.

Sources: README.md.
