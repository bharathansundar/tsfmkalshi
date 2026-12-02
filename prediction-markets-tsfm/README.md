# Learning from prediction-market dynamics

**Does price history improve settlement forecasts beyond the current midquote?**
Science and Technology is the main case study. The same pipeline is repeated in
Economics, Politics, and Climate and Weather, with the original models and
research questions.
A separate extension forecasts **future realized price variance in Science and
Technology only**, using the same model families.

## Presentation and results

- **[Combined presentation](slides/multicategory-presentation.pdf)**: the original template and Science/Tech question order, one new volatility slide after R5 (PDF page 21), and three cross-category slides. It has **23 numbered slides / 28 PDF pages** including the title and roadmaps.
- **[Presenter notes](slides/multicategory-speaker-notes.md)**: a 25-minute speaking plan plus five minutes for questions, with sources and interpretation cues.
- **[Original template](slides/main-template.pdf)** and **[original Science/Tech presentation](slides/presentation.pdf)** remain intact.
- [Cross-category headline comparisons](results/category-summary/category-comparison.pdf) and [four-category primary comparison](figs/multicategory/foundation-vs-price.pdf).
- **[Science/Tech volatility study](studies/science-tech-volatility/README.md)**: [full results](studies/science-tech-volatility/results/), [figures](figs/science-tech-volatility/), and the [slide exhibit](figs/science-tech-volatility/slide-summary.pdf).

| Study | Primary test sample | Complete individual deck | Figures and results |
| --- | --- | --- | --- |
| Science and Technology | 37 events / 62 contracts | [PDF](slides/presentation.pdf) | [Figures](figs/) / [Results](results/) |
| Economics | 32 events / 62 contracts | [PDF](studies/economics/slides/presentation.pdf) | [Figures](studies/economics/figs/) / [Results](studies/economics/results/) |
| Politics | 31 events / 59 contracts | [PDF](studies/politics/slides/presentation.pdf) | [Figures](studies/politics/figs/) / [Results](studies/politics/results/) |
| Climate and Weather | 338 events / 528 contracts | [PDF](studies/climate-and-weather/slides/presentation.pdf) | [Figures](studies/climate-and-weather/figs/) / [Results](studies/climate-and-weather/results/) |

Each individual deck retains the original main-deck order through numbered slide
19/19. The combined deck adds one volatility slide and three comparison slides
before the conclusions.
All figures have vector PDF and 300-dpi PNG versions. The scope includes Market,
recalibrated Market, Brownian, **Chronos-2**, **TabPFN-TS**, and the original
synthetic GBC. It excludes TimesFM, backup analyses, R7-R9, and the separate
supervised challenger experiments.

**Main finding.** Chronos-2 is the validation-selected foundation model in all
four categories. No primary advantage over current price survives the relevant
headline correction. The smaller Science/Tech, Economics and Politics samples
leave wide intervals. Climate offers a useful contrast: raw price, Chronos and
recalibrated price have Brier scores **0.235892, 0.227302 and 0.209089**. The latter
two are observed reductions of **3.6% and 11.4%** relative to raw price.

Climate's corrected C2 comparison favors recalibrated price over raw Chronos
(Holm9 p = **0.0254**). After giving **both** forecasts their own validation
recalibration, Chronos' remaining gain is only **0.16 Brier points**, with a 95%
interval of **-0.28 to +0.63**. Calibration accounts for much of the apparent
gain; additional value from history is not established. The 11.4% reduction
versus raw price is outside the C1-C3 headline test family.

The original Science/Tech results retain Holm correction across C1-C3 (Holm3).
The three added categories use Holm across all nine C1-C3 comparisons (Holm9).
Plotted bootstrap intervals are the original **pointwise** 95% intervals, not
simultaneous intervals. Future-price results are mixed across categories and
horizons; they are secondary and distinct from settlement prediction.

## Science/Tech volatility extension

The new task predicts the **sum of squared hourly midpoint changes** over the
next **6 hours** (primary), with 12 and 24 hours secondary. It uses the original
Science/Tech cohort and whole-event splits, with complete observed target
windows. The primary test has **33 events / 54 contracts**. Forecasts are newly
produced for this target; saved price-forecast uncertainty is not substituted for
realized variance.

| Model role | Volatility task |
| --- | --- |
| Market | Recent realized variance, using the validation-selected EWMA with 48-hour half-life |
| Recalibrated Market | The same EWMA, multiplied by a validation-fitted scale |
| Brownian | Joint hourly quote paths from the original belief filter, including spread noise; expected squared increments |
| Chronos-2 | Fresh forecasts of realized-variance blocks using the pinned foundation checkpoint |
| TabPFN-TS | Fresh forecasts of realized-variance blocks using the pinned foundation checkpoint |
| GBC | The original network architecture retrained on one million simulations for the realized-variance target |

The complete results retain raw and validation-scaled forecasts, all benchmark
candidates, three horizons, event-bootstrap intervals and sensitivity checks.
Primary QLIKE contrasts use a separate **Holm12** family (four models × three
horizons); variance MSE is secondary. This extension follows earlier inspection
of the same cohort and is **exploratory**, not an independent confirmation.
See the [frozen protocol](studies/science-tech-volatility/protocol.json) and
[study documentation](studies/science-tech-volatility/README.md) for target
construction, selection provenance, model adaptations and interpretation.

**Volatility finding.** None of the four models establishes a primary six-hour
QLIKE gain after Holm12 correction. TabPFN-TS reduces observed variance MSE by
**7.2%, 9.1% and 13.7%** at 6, 12 and 24 hours versus the selected, scaled EWMA.
The prespecified 48-hour rolling-variance benchmark achieves larger reductions
of **11.8%, 18.3% and 27.6%** against that same reference. These results do not
establish a robust model advantage over simple market-volatility forecasts.

## Branch provenance and unchanged reference

`codex/science-tech-volatility` starts directly from the PR branch
`codex/multi-category-results` at
`f09ace9aaf46d714072c0ef941684b3689f23a14`.
That branch began at `main` commit
`7dbb6ee257873382f9ab14df8ac9abe29ddd471a`. The original
`marketstudy/` Python source, Science/Tech data, model outputs, figures, original
PDFs and synthetic checkpoint are unchanged. Tracked Python bytecode was removed
and is now ignored.

The three category replications share one source package. Each has its own `study.toml`, `data/`,
`results/`, `figs/` and `slides/`. Only the category and output destination change
in the statistical pipeline. Wrapper scripts handle collection pacing, isolated
paths, verification and reporting. [The source lock](scripts/source-lock.json)
checks the original Python code; Git text line endings are normalized for that
check, while data, forecast and checkpoint checks use exact bytes.
The separate `volatilitystudy/` package adds the new target without changing
the original `marketstudy/` analysis or its saved results.

Every category uses the frozen **December 1, 2025 to November 30, 2026 UTC**
settlement window, top **10% of contracts by lifetime volume**, the original
fixed-maturity parser and quote filters, whole-event temporal splits, 100-step
normalized lifetime, forecast origins **50%, 75%, 90%**, and future-price horizons
**1, 5, 20**. These horizons are fractions of scheduled life, not equal numbers
of wall-clock hours. The primary endpoint is event-weighted outcome Brier at 75%.

See [methods and data dictionary](docs/methods.md),
[category-selection record](docs/provenance/category-selection.md), and
[verification report](docs/provenance/repository-verification.json).
Elections, World and Transportation could not support the unchanged analysis;
Commodities was deferred for acquisition cost. These decisions were made before
model comparisons for those categories. They are not omitted model results.

## Reproduce from the saved inputs

Use **Python 3.12.14**. Commands below run inside `prediction-markets-tsfm/`.
The light requirements are sufficient for rebuilding statistics, plots and PDFs
from the included forecasts. The model requirements are needed only for model
inference or retraining GBC.

```sh
python -m venv .venv
# Activate .venv for your operating system, then:
python -m pip install -r requirements.txt
python -m pip check
```

**Rebuild the combined presentation only**, using the included result files:

```sh
python scripts/multicategory_presentation.py
```

**Rebuild the volatility statistics and figures offline**, then update its
slide in the combined presentation:

```sh
python -m volatilitystudy --reports-only
python scripts/multicategory_presentation.py
# Equivalent, where make is available:
make report-volatility
```

**Rebuild all statistics, figures and presentations offline** from saved
forecasts, then verify the added-category reports:

```sh
python scripts/rebuild_reports.py
# Equivalent, where make is available:
make report-all
```

Run a rebuild in a fresh checkout if you want to retain the committed artifact
bytes. It rewrites the generated reports, not the frozen data or forecasts.
The original `make report`, `make reproduce`, `make refresh-data` and `make test`
remain available for the Science/Tech root.

For a single category:

```sh
# Source/configuration checks, without running the selected analysis stage.
python scripts/replicate.py --root studies/economics --stage evaluate --check-only

# Statistics and figures from saved forecasts.
python scripts/replicate.py --root studies/economics --stage evaluate
python scripts/replicate.py --root studies/economics --stage figures
python scripts/category_presentation.py --source . --root studies/economics
python scripts/verify_replication.py --source . --root studies/economics --deck
```

Replace `studies/economics` with `studies/politics` or
`studies/climate-and-weather`. Omit `--root` on `replicate.py` to use the original
Science/Tech root. Its original deck is rebuilt with
`python -m marketstudy.presentation`.

**Rerun model forecasts** from the included category data:

```sh
python -m pip install -r requirements-models.txt
python scripts/download_weights.py
python scripts/replicate.py --root studies/economics --stage prepare
python scripts/replicate.py --root studies/economics --stage forecast --model Brownian
python scripts/replicate.py --root studies/economics --stage forecast --model Chronos-2
python scripts/replicate.py --root studies/economics --stage forecast --model TabPFN-TS
python scripts/replicate.py --root studies/economics --stage forecast --model GBC
```

The weight downloader uses the exact original pinned revisions and SHA256s.
Foundation weights live in the ignored `.cache/weights/`. GBC uses the original
checkpoint at `results/gbc.pt`, trained on **1,000,000** simulations; its simulator
and training code remain in `marketstudy/gbc.py`. Rebuild reports after inference.

**Rerun all four volatility models**, including training the separate GBC
variance predictor from simulated paths:

```sh
python -m pip install -r requirements-models.txt
python scripts/download_weights.py
python -m volatilitystudy --weights .cache/weights
python scripts/multicategory_presentation.py
```

Replace `.cache/weights` with the directory containing the pinned foundation
checkpoints if stored elsewhere. The volatility study saves its own GBC weights;
it does not overwrite the original settlement/future-price checkpoint.

To collect another category with the same settings:

```sh
python scripts/replicate.py --root studies/new-category --category "Economics" --stage collect
python scripts/replicate.py --root studies/new-category --stage prepare
```

Change the exact category label as appropriate. New collection may produce a
different exchange data vintage. It retains the frozen settlement window unless
you explicitly design a new study. One shared transport limiter coordinates
collectors, starts at one request per second, caps at two, and honors cooldowns.
Category eligibility is checked without weakening the original rules.

## Repository map

```text
prediction-markets-tsfm/
  marketstudy/          Original shared simulation, forecast and evaluation code
  volatilitystudy/      Separate Science/Tech realized-variance forecasting task
  data/                Original Science/Tech frozen analysis data
  results/             Original Science/Tech forecasts, statistics and GBC weights
    category-summary/  Three-category replication comparisons and Holm9 family
  figs/                Original Science/Tech figures
    multicategory/     Presentation comparisons, with source CSVs
    science-tech-volatility/  Volatility report and presentation figures
  slides/              Original template and deck, combined deck and speaker notes
  studies/
    economics/         study.toml + data/results/figs/slides + provenance
    politics/          Same layout
    climate-and-weather/
    science-tech-volatility/  Protocol, direct-target forecasts, results and provenance
  scripts/             Category wrappers, report builders and verification
  tests/               Original scientific tests
  docs/                Methods, collection decisions and execution provenance
```

The individual category provenance bundles bind the final cohorts and forecasts
to their collection snapshots. Some execution records preserve historical
workspace paths; reproduction resolves the included portable files instead.

## Interpretation and reproducibility limits

These are retrospective liquid-contract cohorts, not live-trading backtests.
Lifetime-volume ranking and requiring valid books at all three origins condition
on future liquidity and survival. The extension follows the already viewed
Science/Tech results. A lack of a supported improvement does not prove equality,
market efficiency or universal failure of history models. Category comparisons
are descriptive, with no formal test of differences between categories.

Event weighting avoids treating sibling contracts as independent. Dependence
between different events sharing dates or series can remain. Some future-price
subsets are small, including Climate's five and Politics' four one-step events.
The calibration maps have limited validation support in the smaller categories.

Three previously reviewed implementation limitations are retained for a direct
replication: the Brownian filter counts repeated normalized-grid quotes as new
observations; GBC's simulated complete prefixes differ from cropped real prefixes;
and equal-count reliability bins can split tied prices by ticker order.

The original reference environment was macOS ARM; the replications used Windows
x64 CPU. An original validation-contract check matched Chronos terminal
probabilities within `4.23e-8`; TabPFN differed by up to `0.00326`, while repeated
local runs were identical. This is same-method reproduction, not bitwise
cross-hardware identity. [Runtime and checkpoint records](docs/provenance/runtime/)
record the exact versions and hashes.
