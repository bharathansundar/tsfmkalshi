"""Readable pooled study report and a compact vector summary from saved results."""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

SOURCE = Path(__file__).resolve().parents[1]
INK, TEAL, BLUE, PLUM = "#243340", "#007D74", "#345BA2", "#9B3862"


def read(root, name):
    return pd.read_csv(root / "results" / f"{name}.csv")


def get(frame, **filters):
    for key, value in filters.items():
        frame = frame[frame[key] == value]
    assert len(frame) == 1, filters
    return frame.iloc[0]


def summary_figure(root):
    outcome, price = read(root, "pooling-sensitivity"), read(root, "price-sensitivity")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), layout="constrained")
    specs = [
        ("All events", "event", "Pooled · events"),
        ("All events", "series", "Pooled · series"),
        ("All events", "settlement_week", "Pooled · weeks"),
        ("Equal category weight", "event", "Equal categories"),
        ("Without Climate and Weather", "event", "Without Climate"),
    ]
    for column, (ax, model, color) in enumerate(
        zip(axes, ["Chronos-2", "GBC", "TabPFN-TS"], [BLUE, PLUM, TEAL])
    ):
        for y, (view, cluster, label) in enumerate(specs):
            if column == 0:
                row = get(outcome, view=view, cluster=cluster, comparison="C1")
                point, lo, hi = row.value, row.lo, row.hi
            else:
                row = get(
                    price,
                    view=view,
                    cluster=cluster,
                    model=model,
                    horizon=20,
                    test="CRPS gain" if column == 1 else "Drift slope",
                )
                point, lo, hi = (
                    (row.skill, row.skill_lo, row.skill_hi)
                    if column == 1
                    else (row.value, row.lo, row.hi)
                )
            ax.plot([lo, hi], [y, y], lw=2, color=color)
            ax.scatter(point, y, s=38, color=color, edgecolor="white", zorder=3)
        ax.axvline(0, ls="--", color="#87979C", lw=1)
        ax.set(
            yticks=range(len(specs)),
            yticklabels=[s[2] for s in specs],
            ylim=(4.65, -0.7),
        )
        ax.grid(axis="y", color="#DFE5E7", alpha=0.7)
        ax.set_axisbelow(True)
        ax.set_title(
            [
                "Settlement outcome · Chronos-2",
                "20-step distribution · GBC",
                "20-step drift · TabPFN-TS",
            ][column],
            loc="left",
            fontsize=11,
            weight="bold",
            pad=15,
        )
        ax.set_xlabel(
            [
                "Brier difference × 100\nNegative favors Chronos-2",
                "CRPS skill vs martingale\nPositive favors GBC",
                "Realized-change regression slope\nPositive indicates association",
            ][column]
        )
        if column == 1:
            ax.xaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle(
        "Pooling reveals a secondary drift signal, not an outcome-forecasting win",
        fontsize=15,
        weight="bold",
        x=0.01,
        ha="left",
    )
    fig.supxlabel(
        "Pointwise 95% intervals; all specifications shown use the same frozen forecasts. Multiplicity-adjusted tests are in the report.",
        fontsize=9,
    )
    for suffix in ("pdf", "png"):
        fig.savefig(
            root / "figs" / f"pooled-summary.{suffix}",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.12,
        )
    plt.close(fig)


def embedded(root, name, caption):
    data = base64.b64encode((root / "figs" / f"{name}.png").read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{data}" alt="{html.escape(caption)}"><figcaption>{html.escape(caption)} <a href="figs/{name}.pdf">Vector PDF</a></figcaption></figure>'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=SOURCE / "studies/pooled-categories"
    )
    args = parser.parse_args()
    root = args.root.resolve()
    summary_figure(root)
    comparisons = read(root, "comparisons").set_index("comparison")
    scores = (
        read(root, "proper-scores")
        .query("split == 'test' and origin == 75")
        .set_index("model")
    )
    counts = read(root, "category-counts")
    test = counts[counts.split == "test"]
    n, contracts = test.events.sum(), test.contracts.sum()
    validation_n = int(counts[counts.split == "validation"].events.sum())
    validation_climate = int(
        get(counts, category="Climate and Weather", split="validation").events
    )
    climate = get(counts, category="Climate and Weather", split="test").events / n
    sensitivity = read(root, "pooling-sensitivity")
    price = read(root, "price-sensitivity")
    c1, c2 = comparisons.loc["C1"], comparisons.loc["C2"]
    gbc = get(
        price,
        view="All events",
        cluster="event",
        horizon=20,
        model="GBC",
        test="CRPS gain",
    )
    tab = get(
        price,
        view="All events",
        cluster="event",
        horizon=20,
        model="TabPFN-TS",
        test="Drift slope",
    )
    tab_series = get(
        price,
        view="All events",
        cluster="series",
        horizon=20,
        model="TabPFN-TS",
        test="Drift slope",
    )
    tab_week = get(
        price,
        view="All events",
        cluster="settlement_week",
        horizon=20,
        model="TabPFN-TS",
        test="Drift slope",
    )
    gbc_series = get(
        price,
        view="All events",
        cluster="series",
        horizon=20,
        model="GBC",
        test="CRPS gain",
    )
    gbc_week = get(
        price,
        view="All events",
        cluster="settlement_week",
        horizon=20,
        model="GBC",
        test="CRPS gain",
    )
    equal = get(
        sensitivity, view="Equal category weight", cluster="event", comparison="C1"
    )
    controlled = get(
        sensitivity,
        view="All events",
        cluster="event",
        comparison="Calibrated-FM-minus-calibrated-market",
    )
    price_original = read(root, "price-test")
    gbc_1 = get(price_original, model="GBC", horizon=1)
    gbc_5 = get(price_original, model="GBC", horizon=5)
    price_counts = (
        read(root, "price-category-counts").groupby("horizon")["events"].sum()
    )
    result_links = "".join(
        f'<li><a href="results/{p.name}">{html.escape(p.name)}</a></li>'
        for p in sorted((root / "results").glob("*.csv"))
    )
    figures = [
        (
            "primary-forest",
            "R2: outcome Brier differences at 50%, 75%, and 90% of scheduled life; pointwise intervals.",
        ),
        (
            "reliability-market",
            "R1: pooled test-market calibration; a common validation calibration map is fitted separately at each origin.",
        ),
        (
            "murphy-decomposition",
            "R3: pooled reliability, resolution, and calibration comparisons.",
        ),
        (
            "recalibration",
            "R3: raw gains and gains after giving both model and price their own pooled-validation calibration maps.",
        ),
        (
            "price-test",
            "R4: all four models and all three future-price horizons; original CRPS skill and drift regressions.",
        ),
        ("prior-vs-scale-forest", "R5: the original model comparison including GBC."),
        (
            "category-accuracy",
            "Descriptive accuracy across all retained splits, matching the original data figure; not a test-only result.",
        ),
        (
            "typical-paths",
            "Six seeded example paths, using the original selection routine.",
        ),
        (
            "increment-scale",
            "Original descriptive hourly-increment diagnostics; this is not the abandoned volatility-forecasting task.",
        ),
    ]
    report = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pooled Kalshi analysis</title><style>
body{{font:17px/1.6 system-ui,sans-serif;color:#243340;background:#f4f7f8;margin:0}}main{{max-width:1160px;margin:auto;background:white;padding:38px 48px}}
h1{{font-size:36px;line-height:1.15;margin:10px 0 22px}}h2{{margin-top:38px;font-size:25px}}a{{color:#345ba2}}.eyebrow{{color:#007d74;font-weight:650;letter-spacing:.08em;font-size:13px}}
.lead{{font-size:21px}}.facts{{display:flex;gap:24px;flex-wrap:wrap;border-top:1px solid #dfe5e7;border-bottom:1px solid #dfe5e7;padding:18px 0;margin:24px 0}}.facts b{{font-size:27px;display:block}}
figure{{margin:30px 0}}img{{max-width:100%;height:auto}}figcaption{{font-size:14px;color:#536573}}li{{margin:8px 0}}code{{background:#edf2f3;padding:2px 5px}}pre{{background:#edf2f3;padding:16px;overflow:auto}}.small{{font-size:14px;color:#536573}}@media(max-width:700px){{main{{padding:24px}}h1{{font-size:29px}}}}
</style><main><div class="eyebrow">EXPLORATORY REPLICATION · ORIGINAL MODELS · FOUR CATEGORIES</div>
<h1>Pooling increases precision.<br>It does not produce a robust settlement-forecasting win.</h1>
<p class="lead">The pooled analysis retains a positive, longer-horizon price-drift signal, alongside the original negative outcome-forecasting result. Climate and Weather supplies most observations, so the category breakdown remains essential.</p>
<div class="facts"><div><b>{int(n)}</b>test events</div><div><b>{int(contracts)}</b>test contracts</div><div><b>{climate:.0%}</b>Climate and Weather events</div><div><b>{validation_n}</b>validation events</div></div>
{embedded(root, 'pooled-summary', 'Pooled outcome and longer-horizon price findings, with dependence and category-composition checks.')}
<h2>1. Event outcomes: no supported foundation-model advantage</h2>
<p>At the original primary 75%-life origin, validation-selected Chronos-2 minus current price is <b>{c1.value:+.2f} Brier points</b> (95% CI {c1.lo:+.2f} to {c1.hi:+.2f}; Holm3 p = {c1.holm_p:.3f}). Negative differences favor Chronos. Equal category weights give {equal.value:+.2f} points, reversing the small apparent pooled gain.</p>
<p>The pooled market-calibration benchmark has Brier loss {scores.loc['Recalibrated','brier_q']:.4f}, versus {scores.loc['Market','brier_q']:.4f} for raw price and {scores.loc['Chronos-2','brier_q']:.4f} for raw Chronos. Recalibrated price outperforms raw Chronos by {c2.value:.2f} Brier points in the original event-level headline family (Holm3 p = {c2.holm_p:.3f}); the corresponding series-clustered adjusted p is {get(sensitivity, view='All events', cluster='series', comparison='C2').holm3_p:.3f}. Giving both forecasts their own validation calibration maps leaves Chronos {controlled.value:+.2f} points worse, with an interval including zero.</p>
<h2>2. Future prices: two different secondary findings</h2>
<ul><li><b>GBC distribution forecasts:</b> at 20 steps ahead from 75% elapsed (the 95%-life target), CRPS skill versus the original Brownian martingale distribution is <b>{gbc.skill:.1%}</b> across {int(gbc.events)} events. Event-level Holm24 p = {gbc.holm24_p:.3f}. However, this becomes {gbc_series.holm24_p:.3f} with series clustering and {gbc_week.holm24_p:.3f} with settlement-week clustering. GBC is worse at the shorter horizons: {gbc_1.value:.1%} skill at one step and {gbc_5.value:.1%} at five steps.</li>
<li><b>TabPFN-TS drift:</b> its predicted price change is positively associated with realized change at the 20-step horizon: slope <b>{tab.value:.2f}</b>, 95% CI {tab.lo:.2f} to {tab.hi:.2f}. Holm24 p = {tab.holm24_p:.4f} for events, {tab_series.holm24_p:.4f} for series, and {tab_week.holm24_p:.4f} for settlement weeks. This is the stronger secondary signal under the examined dependence assumptions.</li></ul>
<p>Both findings lose corrected statistical support under equal category weights and when Climate and Weather is excluded. The drift point estimate remains positive; loss of significance does not establish that the effect differs between categories. No formal category-interaction test was conducted.</p>
<p><b>Interpretation:</b> the drift regression indicates information about future changes; it does not test whether the point forecast has lower MSE/MAE than “future price = current price.” CRPS measures distribution forecasts in the original logit-price space. Neither result establishes trading profitability.</p>
<h2>What pooling changes</h2>
<p>Science and Technology, Economics, Politics, and Climate and Weather are combined as a union of the four frozen cohorts. The original top-10% lifetime-volume filter remains <em>within each category</em>. All calendar cutoffs, quote eligibility, event grouping, models, origins, and targets are retained. Prices from different contracts are never concatenated into a synthetic time series.</p>
<p>The original models operate on each contract independently, so their raw cached forecasts are unchanged. The analysis freshly selects the foundation model and refits one calibration map per model and origin on the <b>pooled validation set only</b>. It does not copy the category-specific calibration maps or introduce cross-contract training. Climate supplies {validation_climate} of {validation_n} validation events, so shared calibration is itself dominated by this category.</p>
<p>The original primary estimates give every event equal weight and every contract equal weight within its event. Equal-category and leave-one-category-out results are sensitivity analyses using the same pooled selection and calibration maps. Future-price eligibility differs by horizon: {int(price_counts.loc[1])}, {int(price_counts.loc[5])}, and {int(price_counts.loc[20])} events at 1, 5, and 20 steps. Therefore, changes across horizons also reflect changing samples.</p>
<h2>How much weight to put on this</h2>
<p>These test cohorts had already been inspected before pooling was proposed. The <a href="protocol.json">pooling protocol</a> was written before computing pooled results, but this is still exploratory. Holm3 covers the three pooled primary contrasts; Holm24 covers 12 secondary CRPS-gain and 12 drift tests. Neither correction covers the full history of exploration. Intervals are pointwise, and the individual series/week checks do not model every possible form of dependence.</p>
<p>The <a href="diagnostic-extension.json">secondary robustness checks</a> were added after seeing the first pooled secondary results and were applied to every model/horizon combination. No model, calibration choice, threshold, or favorable slice was selected using these checks. The existing lifetime-volume selection and retained implementation limitations remain unchanged.</p>
<p><b>Presentation implication:</b> show pooling as a supplementary summary alongside the category breakdown. The defensible message is “no clear settlement gains, with exploratory longer-horizon price information,” rather than “the models generally beat prediction markets.”</p>
<h2>Complete original figures</h2>{''.join(embedded(root, name, caption) for name, caption in figures)}
<h2>Reproduction and detailed results</h2>
<p>From the repository's <code>prediction-markets-tsfm</code> directory, use the existing analysis dependencies:</p><pre>python scripts/pooled_analysis.py
python scripts/verify_pooled.py
python scripts/pooled_report.py</pre>
<p>Forecast inference can be regenerated with the original replication commands for each category before pooling; this analysis needs no new model fitting or downloads. <a href="logs/verification.json">Verification</a> checks input hashes, independent outcome/price arithmetic, the original scientific tests, and that corrupting test outcomes cannot change validation selection or calibration. <a href="logs/pooled-run.json">Run provenance</a> records all input hashes.</p>
<details><summary>Saved result files</summary><ul>{result_links}</ul></details>
<p class="small">Base: codex/multi-category-results at f09ace9aaf46d714072c0ef941684b3689f23a14. Main and the existing presentation are unchanged. Volatility forecasting is excluded.</p></main></html>"""
    (root / "report.html").write_text(report, encoding="utf-8")
    print(root / "report.html")


if __name__ == "__main__":
    main()
