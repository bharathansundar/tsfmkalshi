# Final presentation: 30-minute session

Use **presentation_final.pdf** (26 PDF pages, 21 numbered slides). The original
main deck is preserved. Two new result slides follow R2 and R4, respectively;
there is no additional protocol slide. Allow about 25 minutes to speak and five
minutes for questions.

| PDF pages | Topic | Minutes |
| --- | --- | ---: |
| 1–8 | Question, data and forecast clock | 6 |
| 9–14 | Model ladder and evaluation | 6 |
| 15–17 | Science/Tech R1 and R2 | 3 |
| 18 | R2 across four categories | 2 |
| 19–20 | Science/Tech R3 and R4 | 3 |
| 21 | R4 across four categories | 2 |
| 22–26 | R5, limitations, conclusions and questions | 3 |

## New R2 slide (PDF page 18, numbered 14)

Each panel repeats the original outcome task. Rows are the 50%, 75% and 90%
origins; shading highlights the primary 75% origin. Negative differences favor
the model over current price. The shared horizontal scale supports comparison.
GBC remains in R5, as in the original R2 presentation.

Chronos-2 was validation-selected in all four categories. No selected-model
advantage at the primary origin survives the headline correction: Holm3 for the
original Science/Tech C1–C3 tests, Holm9 across the three added categories.
The plotted 95% intervals are pointwise, not simultaneous: an interval excluding
zero does not imply a corrected headline finding. Climate's recalibration gains
show why a price-only recalibration benchmark matters. Do not claim a formal
category interaction test or a universal market-efficiency result.

## Revised R4 and new category comparison (PDF pages 20–21)

Markers and confidence intervals replace connecting lines. The top row of the
comparison is logit-scale CRPS skill against the Brownian-based martingale
predictive distribution centered on current price. Positive skill favors the
model. The bottom row tests drift slopes; zero is the null. Symmetric-log axes
keep large intervals visible, with identical scales across category panels.

All three horizons and all four original price-forecast models are retained.
Sample sizes are omitted from the comparison slides; they remain in the saved
results. Inference uses paired test events, not independent contracts.
The one-step Politics and Climate estimates use only four and five events;
Economics has only seven events at 20 steps. These are particularly uncertain.

Some secondary intervals exclude zero, but they are not multiplicity-adjusted.
Results differ by category and horizon. Neither a CRPS gain nor a nonzero slope
alone establishes lower MSE/MAE than predicting future price equals current price,
or profitable trading after spreads and fees.

## Sources and reproduction

Run `python scripts/final_presentation.py` from the project directory. It reads
`results/primary-forest.csv` and `results/price-test.csv` for Science/Tech and the
same files under each `studies/<category>/results/` directory. No estimates or
model forecasts change. `presentation_final_manifest.json` records input hashes
and the mapping back to the main deck. `figs/final/` contains vector PDFs and
300-dpi PNGs. All original studies retain their complete code, data and results.
