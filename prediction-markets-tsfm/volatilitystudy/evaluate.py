"""Freeze validation choices, then compare all direct volatility forecasts."""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import t as student
from .data import weights, HORIZONS, FLOOR
from . import MODELS

SEED = 41916


def holm(p):
    p = np.asarray(p)
    idx = np.argsort(p)
    v = np.maximum.accumulate(np.minimum(1, p[idx] * (len(p) - np.arange(len(p)))))
    result = np.empty(len(p))
    result[idx] = v
    return result


def losses(y, q):
    return np.log(q) + y / q, (y - q) ** 2


def event_summary(frame):
    q, m = losses(frame.target_rv, frame.prediction)
    return frame.assign(qlike=q, mse=m).groupby("event")[["qlike", "mse"]].mean().mean()


def effect(frame, grouping="event", seed=SEED, draws=9999):
    # Equal-event estimand in every dependence analysis.
    e = frame.groupby("event").agg(
        dq=("gain_qlike", "mean"),
        dm=("gain_mse", "mean"),
        base_mse=("base_mse", "mean"),
        model_mse=("model_mse", "mean"),
        series=("series", "first"),
        settled=("settled_ts", "max"),
    )
    e["week"] = pd.to_datetime(e.settled, unit="s", utc=True).dt.strftime("%G-W%V")
    e["event"] = e.index
    e = e.reset_index(drop=True)
    grouped = e.groupby(grouping).agg(
        dq=("dq", "sum"),
        dm=("dm", "sum"),
        base_mse=("base_mse", "sum"),
        model_mse=("model_mse", "sum"),
        n=("dq", "size"),
    )
    n = len(e)
    g = len(grouped)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(g, np.ones(g) / g, size=draws)
    denom = counts @ grouped.n.to_numpy()
    bq = (counts @ grouped.dq.to_numpy()) / denom
    bm = 1 - (counts @ grouped.model_mse.to_numpy()) / np.maximum(
        counts @ grouped.base_mse.to_numpy(), FLOOR**2
    )
    resid = grouped.dq.to_numpy() - e.dq.mean() * grouped.n.to_numpy()
    se = np.sqrt(g / (g - 1) * sum(resid**2)) / n if g > 1 else np.nan
    stat = e.dq.mean() / se if se > 0 else 0.0
    p = 2 * student.sf(abs(stat), g - 1) if g > 1 else 1.0
    return dict(
        events=n,
        clusters=g,
        gain_qlike=e.dq.mean(),
        lo_qlike=np.quantile(bq, 0.025),
        hi_qlike=np.quantile(bq, 0.975),
        p_qlike=p,
        mse_skill=1 - e.model_mse.mean() / e.base_mse.mean(),
        lo_mse_skill=np.quantile(bm, 0.025),
        hi_mse_skill=np.quantile(bm, 0.975),
    )


def raw_forecasts(out):
    """Read all candidates once, preserving model-family metadata."""
    base = pd.read_csv(out / "forecast-benchmarks.csv")
    fm = pd.concat(
        [pd.read_csv(out / f"forecast-{m}.csv") for m in ["Chronos-2", "TabPFN-TS"]],
        ignore_index=True,
    )
    fm["family"] = "foundation"
    structural = pd.read_csv(out / "forecast-structural.csv")
    return pd.concat([base, fm, structural], ignore_index=True)


def run(out):
    panel = pd.read_csv(out / "targets.csv")
    forecast = raw_forecasts(out)
    assert np.isfinite(forecast.prediction).all() and (forecast.prediction > 0).all()
    assert not forecast.duplicated(["ticker", "model", "variant", "horizon"]).any()
    required = set(
        panel.loc[
            panel.split.isin(["validation", "test"]), ["ticker", "horizon"]
        ].itertuples(index=False, name=None)
    )
    for candidate, group in forecast.groupby(["model", "variant"]):
        supplied = set(group[["ticker", "horizon"]].itertuples(index=False, name=None))
        assert not (
            required - supplied
        ), f"Missing scored targets for {candidate}: {required-supplied}"
    data = forecast.merge(panel, on=["ticker", "horizon"], validate="many_to_one")
    assert (
        data.groupby(["model", "variant", "horizon"])
        .size()
        .groupby("horizon")
        .nunique()
        .eq(1)
        .all()
    )
    data["candidate"] = data.model + " / " + data.variant
    calibrations = {}
    selection_rows = []
    for candidate, d in data.groupby("candidate"):
        val = d[(d.split == "validation") & (d.horizon == 6)]
        w = weights(val)
        factor = float(
            np.clip(np.average(val.target_rv / val.prediction, weights=w), 0.1, 10)
        )
        calibrations[candidate] = factor
        raw = event_summary(val)
        adjusted = val.assign(prediction=np.maximum(FLOOR, val.prediction * factor))
        score = event_summary(adjusted)
        selection_rows.append(
            dict(
                candidate=candidate,
                model=d.model.iloc[0],
                variant=d.variant.iloc[0],
                family=d.family.iloc[0],
                factor=factor,
                validation_qlike=score.qlike,
                validation_mse=score.mse,
                raw_validation_qlike=raw.qlike,
                validation_events=val.event.nunique(),
            )
        )
    ranking = pd.DataFrame(selection_rows).sort_values(
        ["validation_qlike", "candidate"]
    )
    chosen = {
        "benchmark": ranking[ranking.family == "benchmark"].iloc[0].candidate,
        **{
            model: ranking[ranking.model == model].iloc[0].candidate for model in MODELS
        },
    }
    initial = json.loads((out.parent / "provenance/initial-selection.json").read_text())
    for model in ["benchmark", "Chronos-2", "TabPFN-TS"]:
        assert (
            chosen[model] == initial["chosen"][model]
        ), "Previously frozen choice changed"
    for candidate, factor in calibrations.items():
        if candidate in initial["calibration_factors"]:
            assert np.isclose(
                factor,
                initial["calibration_factors"][candidate],
                rtol=1e-12,
                atol=1e-14,
            )
    selection = dict(
        chosen=chosen,
        calibration_factors=calibrations,
        frozen_utc=datetime.now(timezone.utc).isoformat(),
        selection_uses="Validation six-hour QLIKE only",
        protocol_sha256=hashlib.sha256(
            (out.parent / "protocol.json").read_bytes()
        ).hexdigest(),
    )
    selection_path = out / "validation-selection.json"
    if selection_path.exists():
        old = json.loads(selection_path.read_text())
        assert old["chosen"] == chosen and old["calibration_factors"] == calibrations
        assert old["protocol_sha256"] == selection["protocol_sha256"]
    else:
        selection_path.write_text(json.dumps(selection, indent=2) + "\n")
    ranking.to_csv(out / "validation-ranking.csv", index=False)
    # No test scores have been computed before the validation choices above.
    calibrated = data.copy()
    calibrated.prediction = np.maximum(
        FLOOR, calibrated.prediction * calibrated.candidate.map(calibrations)
    )
    allrows = []
    for label, frame in [("raw", data), ("validation-scaled", calibrated)]:
        for (candidate, horizon, split), sub in frame.groupby(
            ["candidate", "horizon", "split"]
        ):
            s = event_summary(sub)
            allrows.append(
                dict(
                    candidate=candidate,
                    horizon=horizon,
                    split=split,
                    version=label,
                    events=sub.event.nunique(),
                    contracts=len(sub),
                    qlike=s.qlike,
                    mse=s.mse,
                )
            )
    pd.DataFrame(allrows).to_csv(out / "all-scores.csv", index=False)
    test = calibrated[calibrated.split == "test"].copy()
    reference = (
        test[test.candidate == chosen["benchmark"]]
        .set_index(["ticker", "horizon"])
        .prediction
    )
    test["base_prediction"] = reference.loc[
        list(zip(test.ticker, test.horizon))
    ].to_numpy()
    q, m = losses(test.target_rv, test.prediction)
    bq, bm = losses(test.target_rv, test.base_prediction)
    test["gain_qlike"] = bq - q
    test["gain_mse"] = bm - m
    test["base_mse"] = bm
    test["model_mse"] = m
    tests = []
    stability = []
    allcontrasts = []
    for (candidate, h), d in test.groupby(["candidate", "horizon"]):
        allcontrasts.append(dict(candidate=candidate, horizon=h, **effect(d)))
    pd.DataFrame(allcontrasts).to_csv(
        out / "all-candidate-comparisons.csv", index=False
    )
    for family, candidate in chosen.items():
        if family == "benchmark":
            continue
        for h in HORIZONS:
            d = test[(test.candidate == candidate) & (test.horizon == h)]
            row = dict(
                family=family,
                candidate=candidate,
                horizon=h,
                contracts=len(d),
                **effect(d),
            )
            for grouping in ["series", "week"]:
                extra = effect(d, grouping)
                row.update(
                    {
                        grouping + "_" + k: v
                        for k, v in extra.items()
                        if k in ["clusters", "lo_qlike", "hi_qlike", "p_qlike"]
                    }
                )
            tests.append(row)
            byevent = d.groupby("event").gain_qlike.mean()
            for grouping in ["event", "series", "week"]:
                dd = d.copy()
                dd["week"] = pd.to_datetime(
                    dd.settled_ts, unit="s", utc=True
                ).dt.strftime("%G-W%V")
                gains = []
                for value in dd[grouping].unique():
                    part = dd[dd[grouping] != value]
                    gains.append(part.groupby("event").gain_qlike.mean().mean())
                stability.append(
                    dict(
                        family=family,
                        horizon=h,
                        check="leave-one-" + grouping + "-out",
                        min_gain=min(gains),
                        max_gain=max(gains),
                    )
                )
            for half, mask in [
                ("Aug-Sep", d.settled_ts < 1790812800),
                ("Oct-Nov", d.settled_ts >= 1790812800),
            ]:
                part = d[mask]
                if part.event.nunique() > 1:
                    stability.append(
                        dict(family=family, horizon=h, check=half, **effect(part))
                    )
    tests = pd.DataFrame(tests)
    tests["holm_p"] = holm(tests.p_qlike)
    tests["holm_family_size"] = len(tests)
    for grouping in ["series", "week"]:
        tests[grouping + "_holm_p"] = holm(tests[grouping + "_p_qlike"])
    tests.to_csv(out / "selected-comparisons.csv", index=False)
    pd.DataFrame(stability).to_csv(out / "stability.csv", index=False)
    test.to_csv(out / "test-ledger.csv.gz", index=False)
    calibrated.to_csv(out / "all-calibrated-forecasts.csv.gz", index=False)
    print("Validation choices:", json.dumps(chosen), flush=True)
    print(
        tests[
            [
                "family",
                "horizon",
                "events",
                "gain_qlike",
                "lo_qlike",
                "hi_qlike",
                "holm_p",
                "mse_skill",
                "series_holm_p",
                "week_holm_p",
            ]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    run(Path("results"))
