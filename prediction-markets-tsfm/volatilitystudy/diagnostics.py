"""Report benchmark and calibration sensitivity without changing frozen selections."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import t as student
from .data import FLOOR, HORIZONS
from .evaluate import effect, losses, holm, raw_forecasts
from . import MODELS


def pair(a, b):
    keys = ["ticker", "horizon"]
    ref = b.set_index(keys).prediction
    d = a.copy()
    d["base_prediction"] = ref.loc[list(zip(a.ticker, a.horizon))].to_numpy()
    q, m = losses(d.target_rv, d.prediction)
    bq, bm = losses(d.target_rv, d.base_prediction)
    d["gain_qlike"] = bq - q
    d["gain_mse"] = bm - m
    d["base_mse"] = bm
    d["model_mse"] = m
    return d


def run(out):
    allf = pd.read_csv(out / "all-calibrated-forecasts.csv.gz")
    selection = json.loads((out / "validation-selection.json").read_text())
    # Read the exact original raw predictions; do not reverse a floored calibration.
    raw = raw_forecasts(out)
    raw["candidate"] = raw.model + " / " + raw.variant
    raw = raw.merge(
        pd.read_csv(out / "targets.csv"),
        on=["ticker", "horizon"],
        validate="many_to_one",
    )
    simple = sorted(allf[allf.family == "benchmark"].candidate.unique())
    rows = []
    for version, frame in [("raw", raw), ("validation-scaled", allf)]:
        for model in MODELS:
            candidate = selection["chosen"][model]
            for h in HORIZONS:
                a = frame[
                    (frame.split == "test")
                    & (frame.candidate == candidate)
                    & (frame.horizon == h)
                ]
                for benchmark in simple:
                    b = frame[
                        (frame.split == "test")
                        & (frame.candidate == benchmark)
                        & (frame.horizon == h)
                    ]
                    rows.append(
                        dict(
                            model=model,
                            candidate=candidate,
                            horizon=h,
                            version=version,
                            benchmark=benchmark,
                            **effect(pair(a, b)),
                        )
                    )
    pd.DataFrame(rows).to_csv(out / "benchmark-sensitivity.csv", index=False)
    # Secondary MSE inference uses the same frozen models and original comparator.
    ledger = pd.read_csv(out / "test-ledger.csv.gz")
    secondary = []
    for family, candidate in selection["chosen"].items():
        if family == "benchmark":
            continue
        for h in HORIZONS:
            d = ledger[(ledger.candidate == candidate) & (ledger.horizon == h)]
            e = (
                d.groupby("event")
                .agg(
                    gain=("gain_mse", "mean"),
                    base=("base_mse", "mean"),
                    model=("model_mse", "mean"),
                    series=("series", "first"),
                    settled=("settled_ts", "max"),
                )
                .reset_index()
            )
            e["week"] = pd.to_datetime(e.settled, unit="s", utc=True).dt.strftime(
                "%G-W%V"
            )
            row = dict(
                family=family, horizon=h, mse_skill=1 - e.model.mean() / e.base.mean()
            )
            for grouping in ["event", "series", "week"]:
                group = e.groupby(grouping).agg(
                    gain=("gain", "sum"),
                    n=("gain", "size"),
                    base=("base", "sum"),
                    model=("model", "sum"),
                )
                n = len(e)
                g = len(group)
                resid = group.gain - e.gain.mean() * group.n
                se = np.sqrt(g / (g - 1) * sum(resid**2)) / n
                stat = e.gain.mean() / se if se else 0
                p = 2 * student.sf(abs(stat), g - 1)
                rng = np.random.default_rng(41916)
                counts = rng.multinomial(g, np.ones(g) / g, size=9999)
                draws = 1 - (counts @ group.model) / (counts @ group.base)
                row.update(
                    {
                        grouping + "_p": p,
                        grouping + "_lo": np.quantile(draws, 0.025),
                        grouping + "_hi": np.quantile(draws, 0.975),
                    }
                )
            secondary.append(row)
    secondary = pd.DataFrame(secondary)
    for grouping in ["event", "series", "week"]:
        secondary[grouping + "_holm_p"] = holm(secondary[grouping + "_p"])
    primary = pd.read_csv(out / "selected-comparisons.csv")
    for grouping, pcol in [
        ("event", "p_qlike"),
        ("series", "series_p_qlike"),
        ("week", "week_p_qlike"),
    ]:
        joint = holm(np.r_[primary[pcol], secondary[grouping + "_p"]])
        primary[grouping + "_joint_holm_p"] = joint[: len(primary)]
        secondary[grouping + "_joint_holm_p"] = joint[len(primary) :]
    primary.to_csv(out / "selected-comparisons.csv", index=False)
    secondary.to_csv(out / "secondary-mse-inference.csv", index=False)
    targets = pd.read_csv(out / "targets.csv")
    shift = []
    for (h, split), d in targets.groupby(["horizon", "split"]):
        e = d.groupby("event").target_rv.mean()
        shift.append(
            dict(
                horizon=h,
                split=split,
                events=len(e),
                mean_rv=e.mean(),
                median_rv=e.median(),
                zero_events=int((e == 0).sum()),
            )
        )
    pd.DataFrame(shift).to_csv(out / "target-distribution-shift.csv", index=False)
    print(
        "Secondary MSE inference:",
        secondary[
            ["family", "horizon", "mse_skill", "event_p", "event_holm_p"]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    run(Path("results"))
