# Learning from prediction-market dynamics

**Does a contract’s price history forecast settlement better than its current midquote?** This Python study compares Kalshi prices, logistic recalibration, a Brownian belief filter, Chronos-2, TabPFN-TS, and a quantile network trained on one million simulated markets.

**[Presentation PDF](slides/presentation.pdf)** · [Poster figures](figs/) · [Paired test results](results/comparisons.csv) · [Study design and data dictionary](docs/methods.md)

## Results

Kalshi listed 9,135 eligible binary contracts in its **Science and Technology** category with settlements from December 1, 2025 through November 30, 2026 UTC. The highest-volume 914 entered the fixed-date and quote checks. The analysis retained 135 contracts from 82 events, including **62 contracts from 37 held-out events**. The middle forecast origin is 75% of scheduled life.

Validation selected Chronos-2. On the test set, its Brier score was **0.1536**, compared with **0.1515** for the midquote. All three prespecified comparisons had intervals spanning zero.

| Headline comparison | Brier difference × 100 | 95% event-bootstrap interval | Holm p |
| --- | ---: | ---: | ---: |
| Chronos-2 minus midquote | +0.21 | −2.57 to +3.09 | 1.000 |
| Chronos-2 minus recalibrated midquote | +1.11 | −0.53 to +2.93 | 0.682 |
| GBC minus Chronos-2 | −0.54 | −2.86 to +1.75 | 1.000 |

Negative differences favor the first forecast. The test permits both meaningful improvements and losses. At the headline origin, the market calibration slope was 1.02 (95% CI 0.59 to 1.45). For the secondary price test, Chronos-2’s one-step CRPS skill was −1.8% (95% CI −15.5% to +8.5%).

## Find a figure

Every figure is available as a vector PDF and a 300 dpi PNG in [figs/](figs/). The presentation preserves the original title, four roadmap pages, and numbered slides through 19/19, for 24 PDF pages.

| Numbered slide | Evidence |
| --- | --- |
| 4 | [Midpoint market accuracy](figs/category-accuracy.pdf) · [Sample counts, life and spreads](results/sample-counts.csv) |
| 5 | [Six fixed-seed event paths](figs/typical-paths.pdf) · [Scale of hourly increments](figs/increment-scale.pdf) |
| 12 · R1 | [Market reliability by origin](figs/reliability-market.pdf) · [Calibration coefficients and joint tests](results/mz-calibration.csv) |
| 13 · R2 | [Brier differences and paired test statistics](figs/primary-forest.pdf) · [Brier and log scores](results/proper-scores.csv) |
| 14 · R3 | [Murphy components and reliability curves](figs/murphy-decomposition.pdf) · [Gains after recalibration](figs/recalibration.pdf) |
| 15 · R4 | [CRPS skill and drift slopes](figs/price-test.pdf) · [Estimates, drift and interval width](results/price-test.csv) |
| 16 · R5 | [Same comparisons with GBC](figs/prior-vs-scale-forest.pdf) · [GBC versus the selected foundation model](results/comparisons.csv) |

## Reproduce

Use Python 3.12. The reference run used CPU inference on Apple Silicon. The frozen exchange data, individual forecasts, simulation-trained checkpoint, and compiled presentation are included.

**Rebuild the statistics, figures, and slides offline** from the saved forecasts after installing the reporting dependencies.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make report
make test
```

**Rerun all models and simulations** from the frozen hourly observations. The first run downloads two public checkpoints. All model inference then runs locally.

```sh
python -m pip install -r requirements-models.txt
make reproduce
```

**Collect exchange data again** with `make refresh-data`. The collector pages through both Kalshi market tiers and verifies that each parent event has settled. The committed snapshot fixes the data vintage used in this presentation. Kalshi can revise metadata between downloads.

## Project layout

| Location | Contents |
| --- | --- |
| [study.toml](study.toml) | Category, UTC window, split boundaries, origins, price horizons, simulation count, bootstrap count and seed |
| [data/](data/) | Ranked contract universe, hourly bid/ask snapshots, normalized paths and source manifest |
| [marketstudy/](marketstudy/) | Collection, clock construction, models, paired inference, figure rendering and slide assembly |
| [results/](results/) | Contract-level outcomes and price forecasts, GBC weights, validation selection, and slide estimates |
| [slides/](slides/) | Main-deck source template and completed presentation |
| [tests/](tests/) | Clock, scoring, event grouping, selection, and presentation checks |

To run a separate category, use a separate checkout, set the exchange category and dates in [study.toml](study.toml), refresh the data, and run the same pipeline. The fixed-date rule parser defines which contracts have an identifiable forecast clock. The supplied presentation template and written interpretation are specific to this study.
