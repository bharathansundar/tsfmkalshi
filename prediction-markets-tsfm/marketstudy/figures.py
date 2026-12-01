"""Build the presentation's publication-sized vector figures and 300 dpi PNGs."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
from scipy.special import ndtri

from . import CFG, DATA, FIGS, MODELS, RESULTS
from .inference import Clusters

COLORS = dict(zip(MODELS, ["#354757", "#766879", "#007D74", "#345BA2", "#BD611F", "#9B3862"]))
ORIGINS = CFG["origins"]
H2 = ORIGINS[1]
INK = "#243340"
GRID = "#DFE5E7"
TEAL = COLORS["Brownian"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.labelcolor": INK,
        "text.color": INK,
        "axes.edgecolor": "#9BA9AD",
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "figure.facecolor": "white",
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    }
)


def finish(fig, name):
    for ext in ["pdf", "png"]:
        fig.savefig(FIGS / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.09)
    plt.close(fig)


def read(name):
    return pd.read_csv(RESULTS / f"{name}.csv")


def dot(ax, row, y, color):
    ax.hlines(y, row.lo, row.hi, color=color, lw=2)
    ax.plot(row.value, y, "o", color=color, ms=6, mec="white", mew=0.6)


def sample_figures(paths):
    half = paths[paths.step == ORIGINS[0]]
    c = Clusters(half.event)
    score = c.interval((half.mid - half.outcome) ** 2)
    fig, ax = plt.subplots(figsize=(4.5, 1.65), layout="constrained")
    ax.barh([0], [score["value"]], color=TEAL, height=0.38)
    ax.hlines(0, score["lo"], score["hi"], color=INK, lw=2)
    ax.plot([score["lo"], score["hi"]], [0, 0], "|", color=INK, ms=9)
    ax.set(
        yticks=[],
        ylim=(-0.4, 0.55),
        xlim=(0, score["hi"] * 1.18),
        xlabel="Brier score at 50% of scheduled life",
    )
    ax.set_title(f"{CFG['category']}  ·  {c.n} events", loc="left")
    ax.text(
        0,
        0.35,
        f"{score['value']:.3f}   (95% CI {score['lo']:.3f} to {score['hi']:.3f})",
        fontsize=10,
    )
    ax.spines["left"].set_visible(False)
    finish(fig, "category-accuracy")
    split = []
    contracts = paths.drop_duplicates("ticker")
    for name in ["train", "validation", "test"]:
        d = contracts[contracts.split == name]
        spreads = paths[paths.split == name].groupby("ticker").spread.median()
        split.append(
            dict(
                split=name.title(),
                events=d.event.nunique(),
                contracts=len(d),
                median_life_days=d.life_days.median(),
                median_spread_cents=round(100 * spreads.median(), 8),
            )
        )
    pd.DataFrame(split).to_csv(RESULTS / "sample-counts.csv", index=False)
    rng = np.random.default_rng(CFG["seed"])
    fig, axes = plt.subplots(
        2, 3, figsize=(6.6, 3.15), sharex=True, sharey=True, layout="constrained"
    )
    for event, ax in zip(rng.choice(sorted(paths.event.unique()), 6, replace=False), axes.flat):
        group = paths[paths.event == event]
        ticker = rng.choice(sorted(group.ticker.unique()))
        path = group[group.ticker == ticker]
        last_book = path.loc[path.mid.last_valid_index()]
        outcome = int(path.outcome.iloc[0])
        color = TEAL if outcome else COLORS["TabPFN-TS"]
        ax.plot(path.step, path.mid, color=color, lw=1.8)
        ax.plot([last_book.step, 100], [last_book.mid, outcome], ":", color=color)
        ax.scatter(100, outcome, s=20, color=color, clip_on=False)
        ax.set_title(event.removeprefix("KX"), fontsize=8.8, loc="left")
        ax.set(xticks=[0, 50, 100], yticks=[0, 0.5, 1], ylim=(-0.05, 1.05))
        ax.grid(axis="y", color=GRID, lw=0.65)
    fig.supxlabel("Scheduled life elapsed (%)", fontsize=11)
    fig.supylabel("YES midquote", fontsize=11)
    fig.legend(
        handles=[
            Line2D([], [], color=TEAL, label="Settled YES"),
            Line2D([], [], color=COLORS["TabPFN-TS"], label="Settled NO"),
        ],
        loc="outside upper center",
        ncols=2,
        fontsize=10,
    )
    finish(fig, "typical-paths")


def increments(paths):
    # Align adjacent *hourly* changes, preserving the one-hour measurement interval.
    hourly = pd.read_csv(DATA / "hourly.csv.gz")
    meta = paths[paths.step == 0].set_index("ticker")
    h = hourly[hourly.ticker.isin(meta.index)].sort_values(["ticker", "ts"]).copy()
    h["mid"] = ((h.bid + h.ask) / 2).where((h.bid > 0) & (h.ask < 1) & (h.ask >= h.bid))
    h["remaining"] = h.ticker.map(meta.life_days) * 24 - (h.ts - h.ticker.map(meta.time)) / 3600
    by = h.groupby("ticker")
    h["prev"] = by.mid.shift()
    h = h[(by.ts.diff() == 3600) & (h.remaining > 0)].dropna(subset=["mid", "prev"]).copy()
    h["dp"] = h.mid - h.prev
    h["dz"] = ndtri(h.mid) - ndtri(h.prev)
    bins = h.groupby(pd.cut(h.prev, np.linspace(0, 1, 11)), observed=True)
    x, y = bins.prev.mean(), bins.dp.std()
    s = np.sqrt(x * (1 - x))
    factor = (s @ y) / (s @ s)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained")
    p = np.linspace(0.005, 0.995, 200)
    a.plot(p, factor * np.sqrt(p * (1 - p)), "--", color=INK, label=r"$c\sqrt{p(1-p)}$")
    a.plot(x, y, "o-", color=TEAL, label="Hourly changes")
    a.set(xlabel="Starting midquote", ylabel="SD of price change", xlim=(0, 1))
    a.legend(fontsize=9)
    h["hours"] = h.remaining + 1
    bins = h.groupby(
        pd.cut(h.hours, np.geomspace(h.hours.min() * 0.999, h.hours.max() * 1.001, 12)),
        observed=True,
    )
    x, y = bins.hours.median().to_numpy(), bins.dz.std().to_numpy()
    b.loglog(x, y, "o-", color=TEAL)
    anchor = np.nanmedian(y * np.sqrt(x))
    b.loglog(x, anchor * x ** (-0.5), "--", color=INK, label="Slope −½")
    b.set(xlabel="Hours to maturity at start", ylabel="SD of probit change")
    b.legend(fontsize=9)
    for ax in (a, b):
        ax.grid(axis="y", color=GRID, lw=0.65)
    finish(fig, "increment-scale")


def reliability_curve(ax, rows, color, label=None, band=True):
    ax.plot(rows.q, rows.value, "o-", color=color, ms=4, lw=1.65, label=label)
    if band:
        ax.fill_between(rows.q, rows.lo, rows.hi, color=color, alpha=0.14)
    ax.set(xlim=(-0.02, 1.02), ylim=(-0.04, 1.04), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])


def calibration(paths):
    data = read("reliability").query("model == 'Market'")
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(8.6, 3.8),
        sharex="col",
        sharey="row",
        height_ratios=[3, 1],
        layout="constrained",
    )
    for (h, d), ax, hist in zip(data.groupby("origin"), axes[0], axes[1]):
        ax.plot([0, 1], [0, 1], "--", color="#89989D", lw=1)
        reliability_curve(ax, d, TEAL)
        ax.set_title(f"{h}% elapsed")
        p = paths[(paths.step == h) & (paths.split == "test")].mid
        hist.hist(p, bins=np.linspace(0, 1, 11), color="#82BEB7", edgecolor="white")
        hist.set(xticks=[0, 0.5, 1], xlabel="Midquote")
        hist.yaxis.set_major_locator(MaxNLocator(2, integer=True))
    axes[0, 0].set_ylabel("YES frequency")
    axes[1, 0].set_ylabel("Count")
    finish(fig, "reliability-market")


def forest(with_gbc):
    data = read("primary-forest")
    models = MODELS[1:] if with_gbc else MODELS[1:-1]
    extent = np.ceil(max(data.hi.abs().max(), data.lo.abs().max()))
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.3), sharey=True, layout="constrained")
    for ax, h in zip(axes, ORIGINS):
        ax.axvline(0, color="#71838A", ls="--", lw=1.2)
        ax.set_title(f"{h}% elapsed" + ("  ·  primary" if h == H2 else ""), loc="left")
        ax.set(xlim=(-extent, extent), ylim=(4.65, -0.65), xticks=[-4, 0, 4])
        for i, name in enumerate(models):
            row = data[(data.origin == h) & (data.model == name)].iloc[0]
            dot(ax, row, i, COLORS[name])
            ax.text(
                1.02,
                i,
                f"{row.t:+.2f}",
                transform=ax.get_yaxis_transform(),
                va="center",
                fontsize=9,
            )
        ax.text(1.02, -0.54, "DM t", transform=ax.get_yaxis_transform(), fontsize=9, weight="bold")
        ax.grid(axis="y", color=GRID, zorder=0)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(models)), models)
    fig.supxlabel(
        "Brier difference from market price × 100     ·     Negative favors the model", fontsize=11
    )
    finish(fig, "prior-vs-scale-forest" if with_gbc else "primary-forest")


def decomposition():
    data = read("murphy")
    best = json.loads((RESULTS / "selection.json").read_text())["best_path"]
    fig, axes = plt.subplots(
        1, 3, figsize=(8.7, 3.4), width_ratios=[1, 1, 1.35], layout="constrained"
    )
    for ax, term, label in zip(axes, ["REL", "RES"], ["Reliability ↓", "Resolution ↑"]):
        for i, name in enumerate(MODELS):
            row = data.query("model == @name and component == @term").iloc[0]
            dot(ax, row, i, COLORS[name])
        ax.set(ylim=(5.55, -0.55), yticks=np.arange(6), xlim=(0, None))
        ax.set_yticklabels(MODELS if term == "REL" else [])
        ax.set_title(label, loc="left")
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.grid(axis="y", color=GRID)
    ax = axes[2]
    ax.plot([0, 1], [0, 1], "--", color="#89989D", lw=1)
    data = read("reliability").query("origin==@H2")
    for m in ["Market", best]:
        reliability_curve(ax, data[data.model == m], COLORS[m], m, band=False)
    ax.set(xlabel="Forecast", ylabel="YES frequency")
    ax.set_title("Calibration", loc="left")
    ax.legend(fontsize=9)
    finish(fig, "murphy-decomposition")
    d = read("recalibration").set_index("model")
    fig, ax = plt.subplots(figsize=(4.5, 3.05), layout="constrained")
    ax.axvline(0, color="#89989D", lw=1, ls="--")
    for i, m in enumerate(MODELS[2:]):
        r = d.loc[m]
        ax.plot([r.raw, r.after], [i, i], color="#87979C", lw=2)
        ax.scatter(r.raw, i, marker="o", facecolor="white", edgecolor=COLORS[m], s=62, zorder=3)
        ax.scatter(r.after, i, marker="D", color=COLORS[m], s=38, zorder=3)
        ax.text(
            1.02,
            i,
            f"{r.share:.0%}" if np.isfinite(r.share) else "n/a",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=9,
        )
    ax.text(1.02, -0.53, "Share¹", transform=ax.get_yaxis_transform(), fontsize=9)
    ax.set(
        yticks=range(4),
        yticklabels=MODELS[2:],
        ylim=(3.6, -0.7),
        xlabel="Brier gain over market × 100",
    )
    ax.legend(
        handles=[
            Line2D([], [], marker="o", mfc="white", color=INK, ls="", label="Raw"),
            Line2D([], [], marker="D", color=INK, ls="", label="Recalibrated"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
        ncols=2,
        fontsize=9,
    )
    finish(fig, "recalibration")


def price_test():
    data = read("price-test")
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.8, 3.7), layout="constrained")
    horizons = CFG["price_horizons"]
    for i, m in enumerate(MODELS[2:]):
        d = data[data.model == m].sort_values("horizon")
        x = np.arange(len(d)) + (i - 1.5) * 0.06
        for ax, y, lo, hi in [(a, d.value, d.lo, d.hi), (b, d.slope, d.slope_lo, d.slope_hi)]:
            ax.errorbar(
                x,
                y,
                yerr=[y - lo, hi - y],
                color=COLORS[m],
                fmt=["o-", "s-", "^-", "D-"][i],
                ms=4.5,
                lw=1.4,
                elinewidth=1,
                capsize=2,
                label=m,
            )
    for ax in (a, b):
        ax.axhline(0, ls="--", lw=1, color=INK)
        ax.set(
            xticks=range(len(horizons)),
            xticklabels=[str(h) for h in horizons],
            xlabel="Steps ahead from 75% elapsed",
        )
        ax.grid(axis="y", color=GRID, lw=0.6)
    a.set_ylabel("CRPS skill vs martingale")
    a.yaxis.set_major_formatter(PercentFormatter(1))
    b.set_yscale("symlog", linthresh=1)
    ticks = [-20, -5, -1, 0, 1, 5, 10]
    b.set_yticks(ticks, [str(value) for value in ticks])
    b.set_ylabel("Drift slope (symmetric log scale)")
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=4)
    finish(fig, "price-test")


def render():
    paths = pd.read_csv(DATA / "paths.csv.gz")
    sample_figures(paths)
    increments(paths)
    calibration(paths)
    forest(False)
    forest(True)
    decomposition()
    price_test()


if __name__ == "__main__":
    render()
