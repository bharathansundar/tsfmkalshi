# Learning from prediction-market dynamics

Does price history improve settlement forecasts beyond the current market price?
This branch preserves the original Science and Technology study and repeats its
models and evaluation in **Economics, Politics, and Climate and Weather**.
It adds a separate **Science/Tech volatility forecasting task** using the same
model families.

- [Combined presentation](prediction-markets-tsfm/slides/multicategory-presentation.pdf): original template, one added Science/Tech volatility slide after R5 (PDF page 21), and three category-comparison slides; **23 numbered slides / 28 PDF pages**.
- [Presenter notes and 30-minute plan](prediction-markets-tsfm/slides/multicategory-speaker-notes.md): approximately 25 minutes of presentation and five minutes for questions.
- [Results, repository layout, and reproduction commands](prediction-markets-tsfm/README.md).
- [Volatility protocol, results, and reproduction](prediction-markets-tsfm/studies/science-tech-volatility/README.md).

This branch, `codex/science-tech-volatility`, starts directly from
`codex/multi-category-results` at `f09ace9aaf46d714072c0ef941684b3689f23a14`.
The original studies remain intact: current price, recalibrated price, Brownian,
Chronos-2, TabPFN-TS, and GBC. For volatility, the market references use recent
realized variance (raw and validation-scaled), both foundation models receive
new variance histories, and Brownian/GBC forecast the new target from paths.
GBC is retrained for volatility; the original checkpoint remains unchanged.
Backup analyses and the separate supervised challenger experiments are excluded.

**Finding:** no validation-selected foundation-model advantage over current price
survives the relevant headline correction in the tested categories. Climate
provides a useful contrast: recalibrated price beats Chronos in the corrected
comparison, and most of Chronos' apparent raw-price gain disappears when both
forecasts receive recalibration. These retrospective cohort results do not prove
market efficiency or trading profitability.

The new Science/Tech volatility task also finds no supported primary QLIKE gain
after correction. Some variance-MSE improvements appear against the selected
benchmark, but a simple rolling-variance reference performs better.
