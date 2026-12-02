"""Figures and a self-contained report for the complete requested model set."""

import base64
import html
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import MODELS

COLORS = {
    "Brownian": "#8b5550",
    "Chronos-2": "#2165a6",
    "TabPFN-TS": "#087f73",
    "GBC": "#8a5aa0",
}
INK = "#173149"


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(
            folder / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white"
        )
    plt.close(fig)


def primary_plot(results, folder):
    """Compact two-panel exhibit designed for the existing PDF slide template."""
    six = results[results.horizon == 6].set_index("family").loc[list(MODELS)]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.0))
    for ax, metric in zip(axes, ["qlike", "mse"], strict=True):
        for i, (model, row) in enumerate(six.iterrows()):
            value = row.gain_qlike if metric == "qlike" else row.mse_skill * 100
            lo = row.lo_qlike if metric == "qlike" else row.lo_mse_skill * 100
            hi = row.hi_qlike if metric == "qlike" else row.hi_mse_skill * 100
            ax.errorbar(
                value,
                i,
                xerr=[[value - lo], [hi - value]],
                fmt="o",
                capsize=4,
                color=COLORS[model],
                ms=6,
                lw=1.8,
            )
        ax.axvline(0, color="#77818a", ls="--", lw=1)
        ax.set_yticks(range(4), list(MODELS) if metric == "qlike" else [""] * 4)
        ax.set_ylim(3.55, -0.65)
        ax.grid(axis="x", alpha=0.16)
        ax.tick_params(axis="y", length=0)
    axes[0].set_title("QLIKE improvement (primary)", loc="left", fontsize=12)
    axes[1].set_title("Variance MSE reduction (%)", loc="left", fontsize=12)
    for ax in axes:
        ax.set_xlabel("Positive favors the model", fontsize=10)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.85, bottom=0.20, wspace=0.18)
    save(fig, folder, "slide-summary")


def render(out, study, figure_root):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "text.color": INK,
            "axes.labelcolor": INK,
        }
    )
    result = pd.read_csv(out / "selected-comparisons.csv")
    scores = pd.read_csv(out / "all-scores.csv")
    shift = pd.read_csv(out / "target-distribution-shift.csv")
    selection = json.loads((out / "validation-selection.json").read_text())
    chosen = selection["chosen"]
    figures = study / "figs"
    figures.mkdir(parents=True, exist_ok=True)
    primary_plot(result, figure_root)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.7))
    for ax, kind in zip(axes, ["qlike", "mse"], strict=True):
        for model, offset in zip(MODELS, [-0.27, -0.09, 0.09, 0.27], strict=True):
            d = result[result.family == model].sort_values("horizon")
            value = d.gain_qlike if kind == "qlike" else 100 * d.mse_skill
            lo = d.lo_qlike if kind == "qlike" else 100 * d.lo_mse_skill
            hi = d.hi_qlike if kind == "qlike" else 100 * d.hi_mse_skill
            ax.errorbar(
                np.arange(3) + offset,
                value,
                yerr=[value - lo, hi - value],
                fmt="o",
                capsize=4,
                color=COLORS[model],
                label=model,
                ms=6,
                lw=1.6,
            )
        ax.axhline(0, color=INK, ls="--", lw=1)
        ax.grid(axis="y", alpha=0.18)
        ax.set_xticks(range(3), ["6 hours\nPrimary", "12 hours", "24 hours"])
        ax.set_xlim(-0.55, 2.55)
    axes[0].set_title("Primary loss: QLIKE", loc="left", fontsize=13)
    axes[0].set_ylabel("QLIKE improvement over selected EWMA")
    axes[1].set_title("Secondary loss: variance squared error", loc="left", fontsize=13)
    axes[1].set_ylabel("MSE reduction versus selected EWMA (%)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
    )
    fig.suptitle(
        "Science and Tech: direct volatility forecasting",
        x=0.02,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.015,
        "Pointwise 95% event-bootstrap intervals. Four fixed model families, Holm12 within each loss.\n"
        "Reference: validation-scaled EWMA (48-hour half-life). Test samples: 33, 26 and 22 events.",
        fontsize=10,
    )
    fig.subplots_adjust(top=0.76, bottom=0.23, wspace=0.30, left=0.08, right=0.98)
    save(fig, figures, "selected-results")

    test = scores[(scores.split == "test") & (scores.version == "validation-scaled")]
    candidates = [chosen[m] for m in MODELS] + [
        "EWMA 12h / default",
        "Trailing 48h / default",
    ]
    names = list(MODELS) + ["EWMA (12h half-life)", "Rolling variance (48h)"]
    matrix = []
    for candidate in candidates:
        matrix.append(
            [
                100
                * (
                    1
                    - test[
                        (test.candidate == candidate) & (test.horizon == h)
                    ].mse.iloc[0]
                    / test[
                        (test.candidate == chosen["benchmark"]) & (test.horizon == h)
                    ].mse.iloc[0]
                )
                for h in [6, 12, 24]
            ]
        )
    matrix = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(10.4, 5.3))
    im = ax.imshow(matrix, cmap="RdBu", vmin=-30, vmax=30, aspect="auto")
    for i in range(len(names)):
        for j in range(3):
            ax.text(
                j,
                i,
                f"{matrix[i,j]:+.1f}%",
                ha="center",
                va="center",
                fontsize=14,
                color="white" if abs(matrix[i, j]) > 19 else INK,
            )
    ax.set_yticks(range(len(names)), names)
    ax.set_xticks(range(3), ["6 hours", "12 hours", "24 hours"])
    ax.tick_params(length=0)
    fig.colorbar(im, ax=ax, pad=0.03, label="MSE reduction versus selected EWMA (%)")
    fig.suptitle(
        "Benchmark choice changes the apparent improvement",
        x=0.01,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.01,
        0.015,
        "Every method uses its validation multiplier. All alternatives were in the original benchmark grid.\n"
        "These descriptive test rankings do not replace the validation-selected reference.",
        fontsize=10,
    )
    fig.subplots_adjust(left=0.29, right=0.96, top=0.85, bottom=0.19)
    save(fig, figures, "benchmark-comparison")

    candidates = [
        chosen["benchmark"],
        "EWMA 12h / default",
        "Trailing 48h / default",
    ] + [chosen[m] for m in MODELS]
    names = ["EWMA 48h", "EWMA 12h", "Rolling 48h"] + list(MODELS)
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 5.7))
    for ax, split in zip(axes, ["validation", "test"], strict=True):
        for version, offset, color in [
            ("raw", -0.18, "#8da7bd"),
            ("validation-scaled", 0.18, "#246789"),
        ]:
            values = [
                scores[
                    (scores.candidate == c)
                    & (scores.horizon == 6)
                    & (scores.split == split)
                    & (scores.version == version)
                ].qlike.iloc[0]
                for c in candidates
            ]
            ax.barh(
                np.arange(len(names)) + offset,
                values,
                height=0.32,
                color=color,
                label=version.replace("-", " "),
            )
        ax.set_yticks(
            range(len(names)), names if split == "validation" else [""] * len(names)
        )
        ax.invert_yaxis()
        ax.axvline(0, color=INK, lw=0.8)
        ax.grid(axis="x", alpha=0.14)
        ax.set_xlabel("Mean QLIKE loss (lower is better)")
        ax.set_title(split.capitalize(), loc="left")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=2,
    )
    fig.suptitle(
        "Validation calibration fails to transfer to test",
        x=0.02,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    ratio = (
        shift[(shift.horizon == 6) & (shift.split == "test")].mean_rv.iloc[0]
        / shift[(shift.horizon == 6) & (shift.split == "validation")].mean_rv.iloc[0]
    )
    fig.text(
        0.02,
        0.01,
        f"Six-hour event-mean realized variance is {ratio:.1f} times higher in test than validation.\n"
        "All scalar corrections use validation only. Raw forecasts remain visible.",
        fontsize=10,
    )
    fig.subplots_adjust(left=0.13, right=0.98, top=0.76, bottom=0.20, wspace=0.20)
    save(fig, figures, "calibration-shift")

    def picture(name):
        encoded = base64.b64encode((figures / f"{name}.png").read_bytes()).decode()
        return f'<img alt="{html.escape(name)}" src="data:image/png;base64,{encoded}">'

    display = result[
        [
            "family",
            "horizon",
            "events",
            "gain_qlike",
            "lo_qlike",
            "hi_qlike",
            "holm_p",
            "mse_skill",
        ]
    ].copy()
    display["mse_skill"] *= 100
    display = display.rename(
        columns={
            "family": "Model",
            "horizon": "Hours",
            "events": "Events",
            "gain_qlike": "QLIKE gain",
            "lo_qlike": "95% lower",
            "hi_qlike": "95% upper",
            "holm_p": "Holm12 p",
            "mse_skill": "MSE reduction (%)",
        }
    )
    table = display.to_html(index=False, border=0, float_format=lambda v: f"{v:.3f}")
    document = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Science and Tech volatility forecasting</title><style>
body{{font:17px/1.6 system-ui,sans-serif;color:#173149;max-width:1100px;margin:40px auto;padding:0 24px}}h1{{font-size:34px;line-height:1.2}}h2{{font-size:23px;margin-top:35px}}img{{width:100%;height:auto}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{padding:8px;border-bottom:1px solid #dce4e9;text-align:left}}th{{background:#eef4f8}}.box{{background:#edf5f8;border-left:4px solid #246789;padding:18px 24px}}a{{color:#2165a6}}
</style><body><p>SCIENCE AND TECHNOLOGY · EXPLORATORY EXTENSION</p>
<h1>Can models forecast future price volatility?</h1>
<p class="box"><strong>The full model comparison does not establish a robust volatility advantage.</strong>
Some point estimates improve on the validation-selected market benchmark. None of the four models passes the primary six-hour QLIKE comparison after Holm12 correction. The result depends on the metric, calibration and benchmark.</p>
<h2>A separate forecasting task</h2>
<p>The target is the sum of squared hourly midpoint changes over the next 6, 12 or 24 hours. This is observed quote realized variance, including quote noise, rather than a latent volatility measure. Six hours is primary. All methods use the same 33 test events and 54 contracts there, starting at the completed exchange hour before the original 75%-life origin. Secondary horizons have 26 and 22 events. The Science and Technology cohort and original event-level temporal splits remain fixed.</p>
<p>Chronos-2 and TabPFN-TS receive new three-hour realized-variance histories with the original pinned checkpoints. Brownian filters the available price prefix and integrates joint future hourly quote paths. GBC uses the original small transformer architecture and simulation prior, retrained on one million simulated markets for a realized-variance target. Its original price checkpoint is unchanged. These adaptations forecast the new target directly, rather than treating marginal price-forecast uncertainty as realized variance.</p>
<p>The market reference forecasts future variance from past squared price changes. Validation selects an EWMA with a 48-hour half-life from seven simple controls. Raw EWMA is the market-volatility benchmark; its validation-scaled version is the recalibrated benchmark. Each model gets the same opportunity for one multiplier. Current price alone is a probability, so using it directly as a variance forecast would compare different quantities.</p>
<h2>All four models and all three horizons</h2>{picture('selected-results')}{table}
<p>Positive gains favor the model. Intervals are pointwise paired event-bootstrap intervals. Holm12 adjusts the four model families across three horizons, separately within each loss. GBC's six-hour bootstrap interval excludes zero, but the cluster t-test with Holm correction does not support an advantage. The asymmetric bootstrap interval and t-test need not agree in this small, heavy-tailed sample. Joint Holm24 and series/week sensitivity results are also saved.</p>
<h2>Simple alternatives remain competitive</h2>{picture('benchmark-comparison')}
<p>The previous favorable TabPFN MSE estimates remain: 7.2%, 9.1% and 13.7% against the selected calibrated EWMA. A simple 48-hour rolling variance achieves 11.8%, 18.3% and 27.6%. These are descriptive comparisons against a fixed reference, not a new selection rule based on test results. All seven controls, both foundation input transformations and raw forecasts are retained in the full score ledger.</p>
<h2>Calibration is sensitive to the time period</h2>{picture('calibration-shift')}
<p>The event-mean six-hour realized variance is {ratio:.1f} times higher in test than validation. Multipliers fitted on the quieter validation sample shrink forecasts and worsen test QLIKE for every displayed method. Gains against the scaled benchmark therefore do not establish that the models outperform raw market-volatility forecasts.</p>
<h2>Scope and limitations</h2>
<p>This extension was requested after the initial foundation-model volatility results had been inspected. Their original choices remain frozen, and the initial protocol and selection are archived. Brownian and GBC specifications were fixed before their comparisons. Restricting the model set to the presentation's original families follows the requested scope; the earlier HAR exploration is not part of this comparison. Holm12/24 do not correct all prior exploratory work or make this a confirmatory study.</p>
<p>The lifetime-volume filter is retrospective. Complete future-window eligibility conditions on quote availability. Hourly prices miss within-hour movements, and only 13 validation events support the primary selection. Models share scored cases but use their native inputs: price paths for the structural models and variance histories for the foundation models. The structural prior's clock, noise assumptions and synthetic duration distribution are modeling choices, not estimates of the actual market mechanism.</p>
<h2>Reproducibility</h2>
<p>Use <code>python -m volatilitystudy --reports-only</code> inside the project to rebuild from the saved direct-volatility forecasts. The full command with <code>--weights PATH</code> reruns both foundation models, retrains volatility GBC and runs Brownian. See <a href="README.md">methods and commands</a>.</p>
<p><a href="results/all-scores.csv">All scores</a> · <a href="results/selected-comparisons.csv">Selected comparisons</a> · <a href="results/benchmark-sensitivity.csv">Benchmark sensitivity</a> · <a href="results/validation-selection.json">Frozen choices</a> · <a href="results/audit.json">Source-data audit</a> · <a href="results/structural-audit.json">Structural audit</a> · <a href="protocol.json">Protocol</a></p>
<p>Loss-function reference: <a href="https://public.econ.duke.edu/~ap172/Patton_vol_proxies_JoE_2011.pdf">Patton (2011), Volatility forecast comparison using imperfect volatility proxies</a>. We use QLIKE and MSE for the observed variance target; no claim that these hourly quotes provide an unbiased latent-volatility proxy is needed for this direct target comparison.</p>
</body></html>"""
    (study / "report.html").write_text(document, encoding="utf-8")
    print("Wrote full volatility report and four figure pairs.", flush=True)
