"""Add R2/R4 category comparisons to the original main presentation.

Run from any directory: python scripts/final_presentation.py
Reads committed statistics only; no fitting, selection or inference is rerun.
The original deck, source package and study results remain unchanged.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import pymupdf as pdf

STUDIES = [
    ("Science and Tech", ROOT),
    ("Economics", ROOT / "studies/economics"),
    ("Politics", ROOT / "studies/politics"),
    ("Climate and Weather", ROOT / "studies/climate-and-weather"),
]
COLORS = {
    "Recalibrated": "#766879",
    "Brownian": "#007d74",
    "Chronos-2": "#345ba2",
    "TabPFN-TS": "#bd611f",
    "GBC": "#9b3862",
}
MARKERS = dict(zip(COLORS, ["v", "o", "s", "^", "D"]))
PRICE_MODELS = ["Brownian", "Chronos-2", "TabPFN-TS", "GBC"]
RED = (0.51, 0.015, 0.035)
INK = (0.12, 0.15, 0.17)
FIGS = ROOT / "figs/final"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(fig, name):
    for suffix in ["pdf", "png"]:
        fig.savefig(FIGS / f"{name}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def legend(fig, models):
    handles = [
        Line2D(
            [],
            [],
            marker=MARKERS[m],
            color=COLORS[m],
            linestyle="none",
            markersize=6,
            label=m,
        )
        for m in models
    ]
    fig.legend(handles=handles, loc="upper center", ncol=len(models), frameon=False)


def price_panel(ax, data, drift=False, shared=False):
    """Point estimates and intervals only: never connect distinct horizons."""
    value, lo, hi = (
        ("slope", "slope_lo", "slope_hi") if drift else ("value", "lo", "hi")
    )
    for j, model in enumerate(PRICE_MODELS):
        rows = data[data.model == model].set_index("horizon").loc[[1, 5, 20]]
        x = np.arange(3) + (j - 1.5) * 0.13
        ax.errorbar(
            x,
            rows[value],
            yerr=[rows[value] - rows[lo], rows[hi] - rows[value]],
            fmt=MARKERS[model],
            linestyle="none",
            color=COLORS[model],
            markersize=4.5,
            capsize=2.5,
            elinewidth=1,
        )
    ax.axhline(0, color="#4a5965", lw=0.8, ls="--")
    ax.set(xlim=(-0.45, 2.45), xticks=[0, 1, 2], xticklabels=["1", "5", "20"])
    ax.grid(axis="y", alpha=0.16)
    if drift:
        ax.set_yscale("symlog", linthresh=1)
        if shared:
            ax.set(ylim=(-85, 85), yticks=[-50, -5, -1, 0, 1, 5, 50])
            ax.set_yticklabels(["−50", "−5", "−1", "0", "1", "5", "50"])
    else:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        if shared:
            ax.set(ylim=(-1.75, 0.7), yticks=[-1.5, -1, -0.5, 0, 0.5])


def figures(outcomes, prices):
    FIGS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#a5b3bb",
            "text.color": INK,
            "axes.labelcolor": INK,
            "pdf.fonttype": 42,
        }
    )
    models = ["Recalibrated", "Brownian", "Chronos-2", "TabPFN-TS"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.4), sharex=True, sharey=True)
    for ax, (label, _), data in zip(axes, STUDIES, outcomes, strict=True):
        ax.axhspan(0.52, 1.48, color="#f4edef", zorder=0)
        ax.axvline(0, color="#4a5965", ls="--", lw=0.8)
        for j, model in enumerate(models):
            rows = data[data.model == model].set_index("origin").loc[[50, 75, 90]]
            y = np.arange(3) + (j - 1.5) * 0.17
            ax.errorbar(
                rows.value,
                y,
                xerr=[rows.value - rows.lo, rows.hi - rows.value],
                fmt=MARKERS[model],
                linestyle="none",
                color=COLORS[model],
                capsize=2.5,
                markersize=4.5,
                elinewidth=1,
            )
        n = int(data[(data.origin == 75) & (data.model == "Chronos-2")].events.iloc[0])
        ax.set(
            title=f"{label}\n{n} test events",
            xlim=(-10, 16),
            ylim=(2.5, -0.5),
            yticks=[0, 1, 2],
            yticklabels=["50%", "75%", "90%"],
            xticks=[-10, 0, 10],
        )
        ax.grid(axis="x", alpha=0.16)
    axes[0].set_ylabel("Forecast origin (% of scheduled life)")
    fig.supxlabel(
        "Model minus current price: Brier score × 100   ·   Negative favors model",
        y=0.01,
    )
    legend(fig, models)
    fig.tight_layout(rect=(0, 0.06, 1, 0.88), w_pad=1.2)
    save(fig, "r2-categories")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
    for ax, drift in zip(axes, [False, True]):
        price_panel(ax, prices[0], drift)
        ax.set_xlabel("Steps ahead from 75% elapsed")
    axes[0].set_ylabel("CRPS skill vs martingale")
    axes[1].set_ylabel("Drift slope (symmetric log scale)")
    legend(fig, PRICE_MODELS)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "r4-science-tech")

    fig, axes = plt.subplots(2, 4, figsize=(14, 5.1), sharex="col", sharey="row")
    for col, ((label, _), data) in enumerate(zip(STUDIES, prices, strict=True)):
        for row in range(2):
            price_panel(axes[row, col], data, drift=bool(row), shared=True)
        counts = (
            data[data.model == "Brownian"]
            .set_index("horizon")
            .loc[[1, 5, 20], "events"]
        )
        axes[0, col].set_title(label)
        axes[1, col].set_xticklabels([f"{h}\n(n={int(n)})" for h, n in counts.items()])
    axes[0, 0].set_ylabel("CRPS skill\nvs martingale")
    axes[1, 0].set_ylabel("Drift slope\n(symmetric log)")
    legend(fig, PRICE_MODELS)
    fig.supxlabel(
        "Steps ahead from 75% elapsed (n = test events at each horizon)", y=0.005
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.92), h_pad=0.7, w_pad=1.2)
    save(fig, "r4-categories")


def clear(page, box):
    page.add_redact_annot(pdf.Rect(box), fill=(1, 1, 1))
    page.apply_redactions(graphics=2)


def text(page, box, words, size=8, bold=False, color=INK, align=0):
    fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
    name = "FinalBold" if bold else "FinalSans"
    page.insert_font(
        fontname=name,
        fontfile=str(fonts / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")),
    )
    spare = page.insert_textbox(
        pdf.Rect(box),
        words,
        fontsize=size,
        fontname=name,
        color=color,
        lineheight=1.22,
        align=align,
    )
    if spare < 0:
        raise ValueError(f"Text overflow: {words}")


def insert_figure(page, name, box=(14, 58, 440, 200)):
    with pdf.open(FIGS / f"{name}.pdf") as fig:
        page.show_pdf_page(pdf.Rect(box), fig, 0)


def comparison(page, title, hypothesis, figure, note):
    clear(page, (10, 5, 444, 27))
    clear(page, (10, 32, 444, 240))
    text(page, (17, 7.5, 442, 27), title, 11.5, True, RED)
    page.draw_rect((13, 38, 441, 56), color=None, fill=(0.965, 0.934, 0.938))
    text(page, (19, 41, 435, 56), hypothesis, 7.2)
    insert_figure(page, figure, (10, 58, 444, 201))
    page.draw_rect((13, 204, 441, 238), color=None, fill=RED)
    text(page, (19, 208, 435, 237), note, 7.6, True, (1, 1, 1))


def main():
    sources, outcomes, prices = [], [], []
    for _, study in STUDIES:
        for filename, destination in [
            ("primary-forest.csv", outcomes),
            ("price-test.csv", prices),
        ]:
            path = study / "results" / filename
            destination.append(pd.read_csv(path))
            sources.append(
                {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}
            )
    figures(outcomes, prices)
    original = ROOT / "slides/presentation.pdf"
    mapping = (
        list(range(17))
        + ["R2 categories", 17, 18, "R4 categories"]
        + list(range(19, 24))
    )
    doc = pdf.open()
    with pdf.open(original) as source:
        assert len(source) == 24, "Expected the original main presentation"
        for entry in mapping:
            source_page = (
                entry
                if isinstance(entry, int)
                else (16 if entry.startswith("R2") else 18)
            )
            doc.insert_pdf(source, from_page=source_page, to_page=source_page)
    clear(doc[19], (14, 58, 440, 200))
    insert_figure(doc[19], "r4-science-tech")
    comparison(
        doc[17],
        "R2  Does history beat price across categories?",
        "Same outcome task at 50%, 75% and 90%; shaded row = primary origin. Pointwise 95% intervals.",
        "r2-categories",
        "No selected foundation-model gain survives headline correction. Science/Tech uses Holm3; the three added categories use Holm9. Climate highlights the value of recalibration.",
    )
    comparison(
        doc[20],
        "R4  Future-price forecasts across categories",
        "Higher CRPS skill is better; zero drift slope is the null. Pointwise 95% intervals; secondary tests.",
        "r4-categories",
        "Signals vary by category and horizon; intervals are not multiplicity-adjusted. Some horizons have very few events. CRPS gains alone do not establish better directional prediction.",
    )
    # Keep main's design page; only scope needs to acknowledge the replications.
    clear(doc[13], (102, 197, 440, 239))
    text(
        doc[13],
        (104, 199, 436, 237),
        "Science/Tech plus three category replications. Same models and origins. Original C1–C3: Holm3; added categories: Holm9 across nine headline comparisons.",
        7.8,
    )
    # Scope changes only; retain the original limitations and conclusion layout.
    for prefix, replacement in [
        (
            "37 test events",
            "37 Science/Tech test events; three added category cohorts. Lifetime-volume ranking and quote availability select liquid, surviving books.",
        ),
        (
            "Generalization to other categories",
            "Generalization to new events, further categories and net-of-spread trading performance remain open questions.",
        ),
    ]:
        page = doc[23]
        block = next(b for b in page.get_text("blocks") if b[4].startswith(prefix))
        box = (block[0], block[1] - 1, block[2] + 3, block[3] + 6)
        clear(page, box)
        text(page, box, replacement, 7.5)
    clear(doc[24], (14, 5, 444, 27))
    text(
        doc[24],
        (17, 7.5, 442, 27),
        "Science and Tech: four questions, four answers",
        11.5,
        True,
        RED,
    )
    # Number non-title/non-roadmap frames without changing their original master.
    count = 0
    for i, page in enumerate(doc):
        if i in [0, 1, 8, 14, 22]:
            continue
        count += 1
        clear(page, (419, 243, 450, 255))
        text(
            page,
            (420, 245, 447, 255),
            f"{count} / 21",
            4.6,
            color=(0.42, 0.45, 0.47),
            align=2,
        )
    assert count == 21
    doc.subset_fonts()
    output = ROOT / "slides/presentation_final.pdf"
    doc.save(output, garbage=4, deflate=True)
    doc.close()
    manifest = {
        "source_presentation": {
            "path": "slides/presentation.pdf",
            "sha256": sha(original),
        },
        "sources": sources,
        "source_page_mapping_zero_based": mapping,
        "physical_pages": 26,
        "numbered_slides": 21,
        "inference": "Unchanged saved estimates; pointwise intervals. R4 is unadjusted secondary analysis.",
        "output_sha256": sha(output),
    }
    (ROOT / "slides/presentation_final_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(output)


if __name__ == "__main__":
    main()
