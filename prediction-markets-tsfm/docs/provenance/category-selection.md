# Category selection and reproducibility

The original **Science and Technology** study stays at the repository's study root. The three added studies use the same code and fixed protocol: settlements from **2025-12-01 to 2026-12-01 UTC**, the highest-volume 10% of contracts within each category, the original scheduled-maturity parser and quote filters, and the original chronological splits. Only the category changes. Category choices used eligibility and acquisition cost, never model scores.

| Added category | Retained contracts | Retained events | Test events | Decision |
| --- | ---: | ---: | ---: | --- |
| Economics | 175 | 83 | 32 | Completed; replaced World after its selected contracts failed the unchanged maturity parser. |
| Politics | 82 | 48 | 31 | Completed as originally selected. |
| Climate and Weather | 2,680 | 1,595 | 338 | Completed after Elections could not support the original calculations. |

The API's primary labels included **Elections**, **Politics**, and **World**, but no **Geopolitics** label. Those first three were selected before model results. World had four top-decile contracts and no parser-eligible paths. Elections retained only four contracts across two events: three validation contracts from one event and one test contract from one event. Its one-class, one-event test sample makes the original calibration and clustered calculations undefined; the original six-event example figure is also undefined. Missing real training data alone was **not** an exclusion rule.

The frozen fallback order was Climate and Weather, Commodities, then Financials. During Climate acquisition, two documented resource-only probes temporarily paused collection while preserving its cache:

- **Commodities** required 67,050 hourly-candle calls after complete catalog enumeration, exceeding the predeclared 10,000-call threshold. It was **resource-deferred**, not scientifically rejected; no candle acquisition or forecasts followed.
- **Transportation** was a final bounded probe with a ten-minute catalog budget and 5,000-call threshold. Its sole selected contract failed the original maturity parser, leaving no eligible paths. Climate then resumed, with no further category probes. Financials was not collected.

Climate's complete original cohort was retained despite its acquisition cost. Small samples were not discarded merely for low power; in particular, its one-step price-path comparison remains published with only five events.

The dated records are [initial taxonomy and choices](collection/category-selection.json), [fallback order](collection/fallback-plan.json), [eligibility clarification](collection/eligibility-logic-clarification.json), [cohort decisions](collection/cohort-decisions.json), [Commodities resource amendment](collection/resource-priority-amendment.json), and [Transportation amendment](collection/final-resource-probe-transportation.json). Evidence for uncompleted attempts is in [attempted-categories/](attempted-categories/). Each completed study contains its source manifest, eligibility counts, saved forecasts, verification manifest, and final-snapshot proof.

The original dependency pins remain in [requirements.txt](../../requirements.txt) and [requirements-models.txt](../../requirements-models.txt). The added runs used the recorded [Python and package versions](runtime/versions.json) on Windows CPU; [environment-freeze.txt](runtime/environment-freeze.txt) and [pip-check.log](runtime/pip-check.log) record that environment. [Checkpoint provenance](runtime/checkpoint-provenance.json) fixes the public model revisions and SHA256 hashes. Model weights are downloaded separately into `.cache/weights`; all categories share the original synthetic GBC checkpoint at `results/gbc.pt`.

[Repository verification](repository-verification.json) records the portable-source checks and offline reporting checks. Absolute workstation paths retained in historical JSON manifests describe the original execution only; they are not executable defaults. The scripts resolve the shared source and study folders locally. The frozen supplied data are the reproducible snapshot; a later API collection may reflect revised exchange metadata.
