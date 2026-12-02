# Learning from prediction-market dynamics

Does price history improve settlement forecasts beyond the current market price?
This branch preserves the original Science and Technology study and repeats its
models and evaluation in **Economics, Politics, and Climate and Weather**.

- **[Final presentation](prediction-markets-tsfm/slides/presentation_final.pdf)**: the main deck plus two category comparisons, immediately after R2 and R4. R4 uses points and confidence intervals without connecting lines. 21 numbered slides / 26 PDF pages; no extra protocol slide.
- [Presenter notes and 30-minute plan](prediction-markets-tsfm/slides/presentation_final_notes.md): approximately 25 minutes of presentation and five minutes for questions.
- [Results, repository layout, and reproduction commands](prediction-markets-tsfm/README.md).

The branch starts from `main` at `7dbb6ee257873382f9ab14df8ac9abe29ddd471a`.
It contains the original slide models only: current price, recalibrated price,
Brownian, Chronos-2, TabPFN-TS, and the original simulated-market GBC checkpoint.
Backup analyses and the separate supervised challenger experiments are excluded.

**Finding:** no validation-selected foundation-model advantage over current price
survives the relevant headline correction in the tested categories. Climate
provides a useful contrast: recalibrated price beats Chronos in the corrected
comparison, and most of Chronos' apparent raw-price gain disappears when both
forecasts receive recalibration. These retrospective cohort results do not prove
market efficiency or trading profitability.
