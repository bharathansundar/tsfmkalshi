"""Fill the 24 main-deck PDF pages, retaining the original masters and page order."""

import json
from pathlib import Path

import pandas as pd
import pymupdf as pdf
from matplotlib import get_data_path

from . import CFG, DATA, FIGS, RESULTS, ROOT

SLIDES = ROOT / "slides"
FONT_DIR = Path(get_data_path()) / "fonts" / "ttf"
RED = (0.51, 0.015, 0.035)
INK = (0.12, 0.15, 0.17)
WHITE = (1, 1, 1)
H2 = CFG["origins"][1]


def clear(page, box=(10, 32, 444, 240)):
    page.add_redact_annot(pdf.Rect(box), fill=WHITE)
    page.apply_redactions(graphics=2)


def text(page, box, words, size=8, bold=False, color=INK, align=0):
    name = "StudyBold" if bold else "StudySans"
    font = FONT_DIR / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    spare = page.insert_textbox(
        pdf.Rect(box),
        words,
        fontsize=size,
        fontname=name,
        fontfile=str(font),
        color=color,
        align=align,
        lineheight=1.22,
    )
    if spare < 0:
        raise ValueError(
            f"Page {page.number + 1}: text exceeds allocated space by {-spare:.1f}: {words}"
        )


def note(page, words, y=204):
    bottom = min(y + 34, 238)
    page.draw_rect((13, y, 441, bottom), color=None, fill=RED)
    text(page, (19, y + 4, 435, bottom - 1), words, 7.8, bold=True, color=WHITE)


def hypothesis(page, words):
    page.draw_rect((13, 38, 441, 56), color=None, fill=(0.965, 0.934, 0.938))
    text(page, (19, 41, 435, 56), words, 7.7)


def figure(page, name, rect):
    with pdf.open(FIGS / f"{name}.pdf") as source:
        page.show_pdf_page(pdf.Rect(rect), source, 0)


def paragraph(page, x, y, w, heading, body, h=43, size=8):
    text(page, (x, y, x + w, y + 14), heading, 8.5, bold=True, color=RED)
    text(page, (x, y + 14, x + w, y + h), body, size)


def table(page, x, y, widths, headers, rows, height=15, size=7):
    for i, row in enumerate([headers, *rows]):
        left = x
        for w, value in zip(widths, row, strict=True):
            text(
                page,
                (left, y + i * height, left + w - 2, y + (i + 1) * height),
                str(value),
                size,
                bold=i == 0,
                color=RED if i == 0 else INK,
            )
            left += w
        if i == 0:
            page.draw_line(
                (x, y + height - 2), (left - 2, y + height - 2), color=(0.74, 0.76, 0.77), width=0.5
            )


def ci(r, prefix=""):
    a, b, c = ("value", "lo", "hi") if not prefix else (prefix, prefix + "_lo", prefix + "_hi")
    return f"{r[a]:+.2f} ({r[b]:+.2f} to {r[c]:+.2f})"


def build():
    d = pdf.open(SLIDES / "main-template.pdf")
    assert len(d) == 24

    def read(name):
        return pd.read_csv(RESULTS / f"{name}.csv")

    s = json.loads((RESULTS / "selection.json").read_text())
    fm, best = s["best_foundation"], s["best_path"]
    c1, c2, c3 = [r for _, r in read("comparisons").iterrows()]
    mz = read("mz-calibration").set_index("origin")
    split = read("sample-counts")
    test = split.set_index("split").loc["Test"]
    r3 = read("recalibration").set_index("model").loc[best]
    price = read("price-test")
    first = price[(price.model == fm) & (price.horizon == CFG["price_horizons"][0])].iloc[0]
    escapes = f"{s['raw_interval_escape']:.1%}"
    category = CFG["category"]
    contracts = pd.read_csv(DATA / "contracts.csv.gz")
    window = (
        pd.Timestamp(CFG["window_start"]).strftime("%b %d, %Y")
        + " through "
        + (pd.Timestamp(CFG["window_end"]) - pd.Timedelta(days=1)).strftime("%b %d, %Y")
    )

    # Title and the four unnumbered roadmaps occupy their original physical pages.
    clear(d[0], (12, 158, 438, 220))
    text(
        d[0],
        (17, 161, 433, 184),
        "Analysis through "
        + (pd.Timestamp(CFG["window_end"]) - pd.Timedelta(days=1)).strftime("%B %d, %Y"),
        8,
    )
    p = d[4]
    clear(p, (10, 163, 444, 217))
    note(
        p,
        f"At 75% elapsed, {fm} minus market was {ci(c1)} Brier points. GBC minus {fm} was {ci(c3)}. Both 95% intervals span zero.",
        177,
    )

    p = d[5]
    clear(p)
    paragraph(
        p,
        17,
        43,
        201,
        "Resolved contracts",
        f"{category} on Kalshi. Settlement window: {window} (UTC).",
        h=50,
    )
    paragraph(
        p,
        17,
        94,
        201,
        "Liquidity and timing",
        f"Top 10% by lifetime contract volume: {int(contracts.selected.sum()):,} of {len(contracts):,}. Fixed-date rules identify the observation clock. Origins require two-sided hourly books and spreads ≤25¢.",
        h=68,
    )
    paragraph(
        p,
        17,
        168,
        201,
        "Unit of inference",
        "A multi-contract event receives the same weight as a single-contract event. Split by event close date.",
        h=54,
    )
    figure(p, "category-accuracy", (224, 42, 438, 124))
    counts = [
        [
            r.split,
            r.events,
            r.contracts,
            f"{r.median_life_days:.1f}",
            f"{r.median_spread_cents:.1f}",
        ]
        for r in split.itertuples()
    ]
    table(
        p,
        225,
        141,
        [54, 35, 42, 36, 50],
        ["Split", "Events", "Contracts", "Life (d)", "Spread (¢)"],
        counts,
        height=16,
        size=6.5,
    )
    text(
        p,
        (225, 211, 437, 237),
        "Medians across contracts. Context score pools the three splits after filtering.",
        6.7,
    )

    p = d[6]
    clear(p)
    figure(p, "typical-paths", (12, 43, 225, 168))
    figure(p, "increment-scale", (232, 43, 442, 168))
    paragraph(
        p,
        17,
        173,
        132,
        "Bounded forecasts",
        f"{escapes} of raw-scale terminal 90% intervals crossed 0 or 1 at the headline origin.",
        h=62,
        size=7.4,
    )
    paragraph(
        p,
        164,
        173,
        130,
        "State-dependent noise",
        "Hourly midquote changes were largest near the middle of the price range.",
        h=62,
        size=7.4,
    )
    paragraph(
        p,
        308,
        173,
        128,
        "Resolution",
        "The dashed slope is the pure-diffusion reference. Settlement reveals the binary payoff.",
        h=62,
        size=7.4,
    )

    p = d[7]
    clear(p, (13, 138, 232, 236))
    paragraph(
        p,
        17,
        144,
        207,
        "Information available at the origin",
        "Hourly YES bid and ask closes, spread, volume and the scheduled maturity.",
        h=41,
        size=7.7,
    )
    paragraph(
        p,
        17,
        187,
        205,
        "One common clock",
        "100 equal portions of scheduled life. Forecast at 50%, 75% and 90%. The 75% origin is primary.",
        h=48,
        size=7.7,
    )
    # Remove the original backup pointers from the two method frames.
    p = d[10]
    clear(p, (217, 69, 439, 180))
    text(
        p,
        (223, 76, 432, 112),
        "At normalized time u, remaining innovation variance is 1 − 0.8u. For filtered belief mean m and variance V, the YES probability is",
        7.8,
    )
    text(p, (223, 114, 430, 133), "Φ(m / √(V + 1 − 0.8u))", 9.4, bold=True)
    text(
        p,
        (223, 137, 431, 198),
        "Standardized Brownian belief accumulates 80% of its innovation variance before maturity. A final independent shock resolves the remaining 20%. A Gaussian filter weights each quote by its spread.",
        7.8,
    )
    p = d[11]
    clear(p, (223, 61, 440, 102))
    text(
        p,
        (225, 63, 435, 82),
        "Past spread and log volume. Time remaining is known through maturity.",
        6.7,
    )
    text(
        p, (225, 84, 435, 102), "Time remaining and seasonal features of the normalized clock.", 6.7
    )
    p = d[12]
    clear(p, (14, 219, 292, 233))

    p = d[13]
    clear(p)
    rows = [
        [
            "Primary endpoint",
            "Outcome Brier at 75% of scheduled life. Log loss is the scoring check.",
        ],
        [
            "Comparisons",
            "C1: selected foundation model vs price. C2: same model vs recalibrated price. C3: GBC vs selected foundation model.",
        ],
        [
            "Selection",
            "Choose the lower event-weighted Brier score on validation. Fit each logistic recalibration on validation at the same origin.",
        ],
        [
            "Inference",
            "Paired event-level loss differences, 2,000 event bootstrap draws, 95% intervals and Holm tests across C1–C3.",
        ],
        [
            "Time split",
            "Train closes before May 1, validation before August 1, test after. Test origins follow validation settlements and test openings follow checkpoint release.",
        ],
        [
            "Scope",
            "One Kalshi category, two foundation models, three forecast origins. R4 evaluates 1, 5 and 20 normalized steps from the headline origin.",
        ],
    ]
    for i, (left, right) in enumerate(rows):
        y = 44 + i * 31
        text(p, (17, y, 101, y + 24), left, 7.8, bold=True, color=RED)
        text(p, (104, y, 436, y + 29), right, 7.9)

    p = d[15]
    clear(p)
    hypothesis(p, "H₀   The calibration intercept is zero and the slope on logit price is one.")
    figure(p, "reliability-market", (14, 63, 283, 196))
    table(
        p,
        291,
        78,
        [34, 30, 30, 50],
        ["Origin", "a", "b", "Joint p"],
        [[f"{h}%", f"{r.a:.2f}", f"{r.b:.2f}", f"{r.p_value:.3f}"] for h, r in mz.iterrows()],
        height=18,
    )
    text(
        p,
        (291, 158, 435, 197),
        "Ten equal-count bins per origin. Shading gives pointwise 95% event-bootstrap intervals.",
        7.2,
    )
    note(
        p,
        f"At 75%, calibration slope was {mz.loc[H2, 'b']:.2f} (95% CI {mz.loc[H2, 'b_lo']:.2f} to {mz.loc[H2, 'b_hi']:.2f}). The joint test gave p = {mz.loc[H2, 'p_value']:.3f}. At 90%, p = {mz.iloc[-1].p_value:.3f}.",
    )

    p = d[16]
    clear(p)
    hypothesis(
        p, "H₀   Price history offers no improvement in Brier score over the current midquote."
    )
    figure(p, "primary-forest", (13, 59, 441, 198))
    note(
        p,
        f"{fm} at 75%: {ci(c1)} vs market and {ci(c2)} vs recalibrated price. Evidence for a change in gain across origins was weak (p = {s['horizon_p']:.2f}).",
    )

    p = d[17]
    clear(p)
    hypothesis(
        p,
        "H₀   After each forecast receives the same recalibration procedure, no model beats the market.",
    )
    figure(p, "murphy-decomposition", (10, 64, 279, 180))
    figure(p, "recalibration", (281, 66, 441, 178))
    text(
        p,
        (17, 180, 437, 203),
        "¹ Share of positive raw gain removed by recalibration. Above 100% means the gain reversed. A raw loss has no attributable gain.",
        6.9,
    )
    note(
        p,
        f"After recalibration, {best} gained {r3.after:.2f} Brier points (95% CI {r3.after_lo:.2f} to {r3.after_hi:.2f}). The interval includes zero.",
    )

    p = d[18]
    clear(p)
    hypothesis(
        p,
        "H₀   No gain in logit-scale CRPS over the martingale predictive distribution, and drift slope is zero.",
    )
    figure(p, "price-test", (14, 58, 440, 200))
    note(
        p,
        f"{fm} one-step skill was {first.value:.1%} (95% CI {first.lo:.1%} to {first.hi:.1%}). All drift-slope intervals included zero. Only fresh future books were scored.",
    )

    p = d[19]
    clear(p)
    hypothesis(
        p,
        "H₀   Training on simulated markets offers no Brier improvement over the selected foundation model.",
    )
    figure(p, "prior-vs-scale-forest", (13, 59, 441, 198))
    note(
        p,
        f"GBC minus {fm}: {ci(c3)} Brier points at 75% elapsed. The sample allows both a gain and a loss for the simulated-market prior.",
    )

    p = d[21]
    clear(p)
    paragraph(
        p,
        17,
        46,
        200,
        "Raw-scale intervals",
        f"{escapes} of {s['raw_interval_n']} raw-scale terminal intervals crossed a probability boundary. The logit transform gives bounded quantiles.",
        h=55,
    )
    paragraph(
        p,
        17,
        111,
        200,
        "Validation recalibration",
        "Model gains changed direction after mapping both forecasts with validation data. A narrow validation split limits that correction.",
        h=60,
    )
    paragraph(
        p,
        17,
        181,
        200,
        "Available future prices",
        "Later targets increasingly lacked a fresh two-sided quote. Each price comparison uses identical observed targets across models.",
        h=57,
    )
    paragraph(
        p,
        235,
        46,
        199,
        "Limitations",
        f"{int(test.events)} test events from one platform and category. Ranking on lifetime volume and requiring quotes at all origins select for liquid, surviving books.",
        h=65,
    )
    paragraph(
        p,
        235,
        117,
        199,
        "Interpretation",
        "Fees and risk premia can separate midquotes from event probabilities. The GBC result depends on the diffusion, jump and quote-noise prior.",
        h=57,
    )
    paragraph(
        p,
        235,
        182,
        199,
        "What is left",
        "Generalization to other categories and net-of-spread trading performance remain open questions.",
        h=54,
    )

    p = d[22]
    clear(p)
    answers = [
        (
            "Q1   Calibration",
            f"75% slope {mz.loc[H2, 'b']:.2f} ({mz.loc[H2, 'b_lo']:.2f} to {mz.loc[H2, 'b_hi']:.2f}). Adjusted {best} gain {r3.after:+.2f} ({r3.after_lo:+.2f} to {r3.after_hi:+.2f}).",
            "R1, R3",
        ),
        (
            "Q2   Outcome history",
            f"{fm} minus market at 75%: {ci(c1)} Brier points. Across-origin p = {s['horizon_p']:.2f}.",
            "R2",
        ),
        (
            "Q3   Price changes",
            f"One-step {fm} CRPS skill {first.value:.1%} ({first.lo:.1%} to {first.hi:.1%}). Drift slope {ci(first, 'slope')}.",
            "R4",
        ),
        ("Q4   Market-specific prior", f"GBC minus {fm} at 75%: {ci(c3)} Brier points.", "R5"),
    ]
    for i, (a, b, c) in enumerate(answers):
        y = 47 + i * 36
        text(p, (17, y, 137, y + 30), a, 7.9, bold=True, color=RED)
        text(p, (140, y, 398, y + 32), b, 8.0)
        text(p, (404, y, 439, y + 27), c, 7.1, bold=True)
    note(
        p,
        "The test events leave the current midquote competitive with both foundation models and the simulated-market prior.",
        202,
    )
    p = d[23]
    clear(p, (12, 101, 443, 167))
    text(p, (20, 112, 434, 138), "Project repository  /  prediction-markets-tsfm", 8, align=1)
    d.set_metadata(
        {
            "title": "Learning from Prediction-Market Dynamics with Time-Series Foundation Models",
            "author": "Basia Karwowska, Bharathan Sundar, Tongtong Jin, Vincent Drenth",
        }
    )
    dest = SLIDES / "presentation.pdf"
    tmp = dest.with_suffix(".part")
    d.subset_fonts()
    d.save(tmp, garbage=4, deflate=True)
    d.close()
    tmp.replace(dest)


if __name__ == "__main__":
    build()
