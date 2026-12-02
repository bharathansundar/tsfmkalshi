# Learning from prediction-market dynamics

**Does price history improve settlement forecasts beyond the current midquote?**
Science and Technology is the main case study. The same pipeline is repeated in
Economics, Politics, and Climate and Weather, with the original models and
research questions.

## Presentation and results

- **[Final presentation](slides/presentation_final.pdf)**: the original main presentation, with exactly two category-comparison slides immediately after R2 and R4. It has 21 numbered slides / 26 PDF pages, including the title and roadmaps. R4 uses points and confidence intervals without connecting lines; no extra protocol slide is added.
- **[Presenter notes](slides/presentation_final_notes.md)**: a 25-minute speaking plan plus five minutes for questions, with interpretation cues.
- **[Original template](slides/main-template.pdf)** and **[original Science/Tech presentation](slides/presentation.pdf)** remain intact.
- [R2 category comparison](figs/final/r2-categories.pdf), [R4 category comparison](figs/final/r4-categories.pdf), and [revised Science/Tech R4](figs/final/r4-science-tech.pdf). Source hashes and page mapping: [final manifest](slides/presentation_final_manifest.json).

| Study | Primary test sample | Complete individual deck | Figures and results |
| --- | --- | --- | --- |
| Science and Technology | 37 events / 62 contracts | [PDF](slides/presentation.pdf) | [Figures](figs/) / [Results](results/) |
| Economics | 32 events / 62 contracts | [PDF](studies/economics/slides/presentation.pdf) | [Figures](studies/economics/figs/) / [Results](studies/economics/results/) |
| Politics | 31 events / 59 contracts | [PDF](studies/politics/slides/presentation.pdf) | [Figures](studies/politics/figs/) / [Results](studies/politics/results/) |
| Climate and Weather | 338 events / 528 contracts | [PDF](studies/climate-and-weather/slides/presentation.pdf) | [Figures](studies/climate-and-weather/figs/) / [Results](studies/climate-and-weather/results/) |

Each individual deck retains the original main-deck order through numbered slide
19/19. The final deck adds R2 and R4 comparisons directly after their original counterparts. The older `multicategory-presentation.pdf` and its notes are retained as historical artifacts, not the final talk.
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

## What stays the same as main

This branch starts directly from `main` at
`7dbb6ee257873382f9ab14df8ac9abe29ddd471a`. The original
`marketstudy/` Python source, Science/Tech data, model outputs, figures, original
PDFs and synthetic checkpoint are unchanged. Tracked Python bytecode was removed
and is now ignored.

The new studies share one source package. Each has its own `study.toml`, `data/`,
`results/`, `figs/` and `slides/`. Only the category and output destination change
in the statistical pipeline. Wrapper scripts handle collection pacing, isolated
paths, verification and reporting. [The source lock](scripts/source-lock.json)
checks the original Python code; Git text line endings are normalized for that
check, while data, forecast and checkpoint checks use exact bytes.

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

**Rebuild the final presentation only**, using the included result files (no model rerun):

```sh
python scripts/final_presentation.py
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
  data/                Original Science/Tech frozen analysis data
  results/             Original Science/Tech forecasts, statistics and GBC weights
    category-summary/  Three-category replication comparisons and Holm9 family
  figs/                Original Science/Tech figures
    final/             Final R2/R4 comparison figures and points-only S&T R4
    multicategory/     Earlier presentation comparisons, with source CSVs
  slides/              presentation_final.pdf, notes, original and earlier decks
  studies/
    economics/         study.toml + data/results/figs/slides + provenance
    politics/          Same layout
    climate-and-weather/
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
