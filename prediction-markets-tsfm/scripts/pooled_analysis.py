"""Pool the four frozen cohorts and rerun the unchanged R1-R5 evaluation.

Usage: python scripts/pooled_analysis.py [--root studies/pooled-categories]
Raw forecasts are reused because no original model learns across real contracts.
Calibration and model selection are freshly fitted on pooled validation rows.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import json
import math
from pathlib import Path
import tomllib

import numpy as np
import pandas as pd
from scipy.stats import t

from replicate import configure, digest, inject, verify_source, write_json

SOURCE = Path(__file__).resolve().parents[1]
COHORTS = {
    "Science and Technology": ".",
    "Economics": "studies/economics",
    "Politics": "studies/politics",
    "Climate and Weather": "studies/climate-and-weather",
}
MODELS = ["Brownian", "Chronos-2", "TabPFN-TS", "GBC"]


def csv(path, frame):
    compression = {"method": "gzip", "mtime": 0} if path.suffix == ".gz" else None
    frame.to_csv(path, index=False, compression=compression)


def prepare(source, root, config):
    """Check cohort disjointness, temporal eligibility, pairing, and provenance."""
    frames, provenance, categories = {}, {}, []
    paths = ["data/contracts.csv.gz", "data/paths.csv.gz", "data/hourly.csv.gz"]
    paths += [
        f"results/{kind}-{model}.csv.gz"
        for kind in ("outcomes", "prices")
        for model in MODELS
    ]
    original = tomllib.loads((source / "study.toml").read_text())
    for category, relative in COHORTS.items():
        cohort = source / relative
        cfg = tomllib.loads((cohort / "study.toml").read_text())
        assert cfg["category"] == category
        assert {k: v for k, v in cfg.items() if k != "category"} == {
            k: v for k, v in original.items() if k != "category"
        }, "Calendar, filters, or model configurations differ"
        provenance[str((cohort / "study.toml").relative_to(source))] = digest(
            cohort / "study.toml"
        )
        loaded = {}
        for name in paths:
            path = cohort / name
            provenance[str(path.relative_to(source)).replace("\\", "/")] = digest(path)
            frame = pd.read_csv(path)
            assert "category" not in frame
            frame["category"] = category
            frames.setdefault(name, []).append(frame)
            loaded[name] = frame
        catalog = loaded["data/contracts.csv.gz"]
        chosen = catalog[catalog.selected == 1]
        assert len(chosen) == math.ceil(config["volume_fraction"] * len(catalog))
        assert catalog.volume_fp.is_monotonic_decreasing
        settled = pd.to_datetime(catalog.settlement_ts, format="mixed", utc=True)
        assert settled.between(
            pd.Timestamp(config["window_start"]),
            pd.Timestamp(config["window_end"]),
            inclusive="left",
        ).all()
        p = loaded["data/paths.csv.gz"]
        assert set(p.ticker) <= set(chosen.ticker)
        assert not p.duplicated(["ticker", "step"]).any()
        assert p.groupby("ticker").size().eq(config["steps"]).all()
        eligible = p.drop_duplicates("ticker")
        for split, rows in eligible.groupby("split"):
            categories.append(
                dict(
                    category=category,
                    split=split,
                    events=rows.event.nunique(),
                    contracts=len(rows),
                )
            )
        for model in MODELS:
            f = loaded[f"results/outcomes-{model}.csv.gz"]
            expect = p[(p.split != "train") & p.step.isin(config["origins"])].rename(
                columns={"step": "origin", "mid": "p", "outcome": "y"}
            )
            check = f.merge(
                expect,
                on=["ticker", "event", "split", "origin", "category"],
                validate="one_to_one",
                suffixes=("", "_source"),
            )
            assert len(check) == len(f) == len(expect)
            np.testing.assert_allclose(check.p, check.p_source, atol=1e-14)
            np.testing.assert_array_equal(check.y, check.y_source)
            assert np.isfinite(f.q).all() and f.q.between(0, 1).all()
    pooled = {
        name: pd.concat(parts, ignore_index=True) for name, parts in frames.items()
    }
    catalog, p = pooled["data/contracts.csv.gz"], pooled["data/paths.csv.gz"]
    assert not catalog.ticker.duplicated().any(), "A contract appears in two categories"
    assert (
        catalog.groupby("event_ticker").category.nunique().eq(1).all()
    ), "An event crosses categories"
    assert p.groupby("event").split.nunique().eq(1).all(), "An event crosses splits"
    assert p.groupby("event").category.nunique().eq(1).all()
    origins = p[p.step.isin(config["origins"])]
    assert origins.mid.notna().all() and (origins.quote_ts <= origins.time).all()
    val = catalog[catalog.event_ticker.isin(p[p.split == "validation"].event)]
    last_val = pd.to_datetime(val.settlement_ts, format="mixed", utc=True).max()
    first_test = pd.to_datetime(
        origins[origins.split == "test"].time.min(), unit="s", utc=True
    )
    assert last_val < first_test
    metadata = catalog[
        ["ticker", "event_ticker", "series", "settlement_ts", "category"]
    ].copy()
    # All contracts belonging to an event use the same settlement-week cluster.
    settlement = pd.to_datetime(catalog.settlement_ts, format="mixed", utc=True)
    event_end = settlement.groupby(catalog.event_ticker).max()
    metadata["settlement_week"] = metadata.event_ticker.map(event_end).dt.strftime(
        "%G-W%V"
    )
    assert metadata.groupby("event_ticker").series.nunique().eq(1).all()
    csv(
        root / "results/contract-metadata.csv", metadata[metadata.ticker.isin(p.ticker)]
    )
    csv(root / "results/category-counts.csv", pd.DataFrame(categories))
    for name, frame in pooled.items():
        if name.startswith("results/"):
            key = ["ticker", "origin"] + (["horizon"] if "prices-" in name else [])
            assert not frame.duplicated(key).any()
        csv(root / name, frame)
    return dict(
        input_sha256=provenance,
        latest_validation_settlement=last_val.isoformat(),
        earliest_test_forecast=first_test.isoformat(),
        disjoint_categories=True,
        whole_event_splits=True,
        raw_forecast_pooling=True,
    )


def holm(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1))
    )
    return adjusted


def cluster_estimate(frame, values, weights, cluster, draws, seed, baseline=None):
    """Cluster sandwich and pairs bootstrap, preserving the weighted estimand.

    Scores are first averaged within events. Series/week clustering changes
    uncertainty, not the equal-event point estimate. Equal-category event draws
    are stratified to retain the four fixed categories' weights.
    """
    x, w = np.asarray(values), np.asarray(weights, dtype=float)
    w = w / w.sum()
    point = float(w @ x)
    columns = x[:, None] if baseline is None else np.column_stack([x, baseline])
    ids, codes = np.unique(frame[cluster], return_inverse=True)
    groups = len(ids)
    rng = np.random.default_rng(seed)
    stratified = cluster == "event" and not np.allclose(w, w[0])
    components, degrees = [], []
    if stratified:
        boots = np.zeros((draws, columns.shape[1]))
        for category in frame.category.unique():
            mask = (frame.category == category).to_numpy()
            n = int(mask.sum())
            counts = rng.multinomial(n, np.full(n, 1 / n), size=draws)
            boots += counts @ (columns[mask] * w[mask, None])
            components.append(w[mask].sum() ** 2 * x[mask].var(ddof=1) / n)
            degrees.append(n - 1)
    else:
        mass = np.bincount(codes, weights=w, minlength=groups)
        total = np.column_stack(
            [np.bincount(codes, weights=w * col, minlength=groups) for col in columns.T]
        )
        counts = rng.multinomial(groups, np.full(groups, 1 / groups), size=draws)
        boots = (counts @ total) / (counts @ mass)[:, None]
    influence = np.bincount(codes, weights=w * (x - point), minlength=groups)
    se = (
        np.sqrt(groups / (groups - 1) * (influence @ influence))
        if groups > 1
        else np.nan
    )
    df = groups - 1
    if stratified:
        variance = sum(components)
        se = np.sqrt(variance)
        df = variance**2 / np.sum(np.array(components) ** 2 / degrees)
    statistic = point / se if se > 0 else np.nan
    lo, hi = np.quantile(boots[:, 0], [0.025, 0.975])
    result = dict(
        value=point,
        lo=lo,
        hi=hi,
        se=se,
        t=statistic,
        df=df,
        p_value=2 * t.sf(abs(statistic), df),
        clusters=groups,
        events=len(frame),
    )
    if baseline is not None:
        skill_lo, skill_hi = np.quantile(boots[:, 0] / boots[:, 1], [0.025, 0.975])
        result.update(
            skill=point / (w @ baseline), skill_lo=skill_lo, skill_hi=skill_hi
        )
    return result


def drift_estimate(rows, cluster, equal_categories=False):
    """Original event-weighted drift regression with alternate dependence units."""
    w = 1 / rows.groupby("event").ticker.transform("size").to_numpy()
    if equal_categories:
        event_counts = rows.groupby("category").event.nunique()
        w /= rows.category.map(event_counts).to_numpy()
    x = np.column_stack([np.ones(len(rows)), rows.drift])
    y = rows.change.to_numpy()
    coef = np.linalg.lstsq(np.sqrt(w)[:, None] * x, np.sqrt(w) * y, rcond=None)[0]
    ids, codes = np.unique(rows[cluster], return_inverse=True)
    bread = np.linalg.pinv(x.T @ (w[:, None] * x))
    meat = np.column_stack(
        [
            np.bincount(codes, weights=w * (y - x @ coef) * col, minlength=len(ids))
            for col in x.T
        ]
    )
    covariance = bread @ (meat.T @ meat) @ bread * len(ids) / (len(ids) - 1)
    se, df = np.sqrt(covariance[1, 1]), len(ids) - 1
    return dict(
        value=coef[1],
        lo=coef[1] - t.ppf(0.975, df) * se,
        hi=coef[1] + t.ppf(0.975, df) * se,
        se=se,
        t=coef[1] / se,
        p_value=2 * t.sf(abs(coef[1] / se), df),
        df=df,
        clusters=len(ids),
        events=rows.event.nunique(),
        contracts=len(rows),
    )


def price_sensitivities(study, price, metadata, protocol):
    """Report all horizon/model combinations under identical diagnostic checks.

    This extension was added after the first pooled secondary results were seen;
    it is a robustness diagnosis, not another validation or model-selection step.
    """
    price = price.merge(
        metadata[["ticker", "series", "settlement_week"]],
        on="ticker",
        validate="many_to_one",
    )
    records = []
    views = {"All events": price, "Equal category weight": price}
    views.update(
        {f"Only {category}": price[price.category == category] for category in COHORTS}
    )
    views.update(
        {
            f"Without {category}": price[price.category != category]
            for category in COHORTS
        }
    )
    for view, sample in views.items():
        for horizon, horizon_rows in sample.groupby("horizon"):
            base = (
                horizon_rows[horizon_rows.model == "Brownian"]
                .set_index("ticker")
                .null_crps
            )
            for model, group in horizon_rows.groupby("model"):
                rows = group.assign(base=base.loc[group.ticker].to_numpy())
                rows["gain"] = rows.base - rows.crps
                event = (
                    rows.groupby(["event", "category", "series", "settlement_week"])[
                        ["base", "gain"]
                    ]
                    .mean()
                    .reset_index()
                )
                weights = np.ones(len(event))
                equal = view == "Equal category weight"
                if equal:
                    weights /= (
                        event.groupby("category").event.transform("size").to_numpy()
                    )
                clusters = (
                    ["event", "series", "settlement_week"]
                    if view in ("All events", "Equal category weight")
                    else ["event"]
                )
                for cluster in clusters:
                    if event[cluster].nunique() < 2:
                        continue
                    common = dict(
                        view=view, horizon=horizon, model=model, cluster=cluster
                    )
                    records.append(
                        dict(
                            **common,
                            test="CRPS gain",
                            **cluster_estimate(
                                event,
                                event.gain,
                                weights,
                                cluster,
                                protocol["diagnostic_bootstrap_draws"],
                                protocol["seed"],
                                baseline=event.base.to_numpy(),
                            ),
                        )
                    )
                    records.append(
                        dict(
                            **common,
                            test="Drift slope",
                            **drift_estimate(rows, cluster, equal),
                        )
                    )
    result = pd.DataFrame(records)
    for _, group in result.groupby(["view", "cluster"]):
        result.loc[group.index, "holm24_p"] = holm(group.p_value)
        for _, family in group.groupby("test"):
            result.loc[family.index, "holm12_p"] = holm(family.p_value)
    csv(study.RESULTS / "price-sensitivity.csv", result)


def sensitivities(study, protocol):
    from marketstudy import evaluate as ev
    from marketstudy.geometry import logits
    from marketstudy.inference import clustered_regression, contrast

    test, best, _ = ev.outcome_scores()
    # Save the actual pooled maps, including the market map, for inspection.
    raw = ev.read_all("outcomes")
    raw = pd.concat(
        [raw, raw[raw.model == "Brownian"].assign(model="Market", q=lambda d: d.p)]
    )
    coefficients = []
    for (model, origin), group in raw.groupby(["model", "origin"]):
        val = group[group.split == "validation"]
        a, b = clustered_regression(
            val, logits(val.q), val.y, logistic=True, calibration=True
        )
        coefficients.append(
            dict(
                model=model,
                origin=origin,
                intercept=a,
                slope=b,
                validation_events=val.event.nunique(),
                validation_contracts=len(val),
            )
        )
    csv(study.RESULTS / "pooled-calibration.csv", pd.DataFrame(coefficients))
    csv(study.RESULTS / "pooled-test-predictions.csv.gz", test)
    meta = pd.read_csv(study.RESULTS / "contract-metadata.csv").drop_duplicates(
        "event_ticker"
    )
    e = (
        test[test.origin == 75]
        .groupby(["event", "model"])[["brier_q", "brier_adjusted"]]
        .mean()
    )
    losses, adjusted = e.brier_q.unstack(), e.brier_adjusted.unstack()
    event = (
        meta.set_index("event_ticker")
        .loc[losses.index, ["category", "series", "settlement_week"]]
        .rename_axis("event")
        .reset_index()
    )
    deltas = {
        "C1": 100 * (losses[best] - losses.Market),
        "C2": 100 * (losses[best] - losses.Recalibrated),
        "C3": 100 * (losses.GBC - losses[best]),
        "Calibrated-FM-minus-calibrated-market": 100
        * (adjusted[best] - adjusted.Market),
        "Recalibrated-market-minus-raw-market": 100
        * (losses.Recalibrated - losses.Market),
    }
    for name, values in deltas.items():
        event[name] = values.to_numpy()
    csv(study.RESULTS / "event-loss-differences.csv", event)
    records = []
    views = {"All events": event, "Equal category weight": event}
    views.update(
        {f"Only {category}": event[event.category == category] for category in COHORTS}
    )
    views.update(
        {
            f"Without {category}": event[event.category != category]
            for category in COHORTS
        }
    )
    for view, sample in views.items():
        weights = np.ones(len(sample))
        if view == "Equal category weight":
            weights = 1 / sample.groupby("category").event.transform("size").to_numpy()
        clusters = (
            ["event", "series", "settlement_week"]
            if view in ("All events", "Equal category weight")
            else ["event"]
        )
        for cluster in clusters:
            group = []
            for comparison in deltas:
                row = dict(
                    view=view,
                    cluster=cluster,
                    comparison=comparison,
                    **cluster_estimate(
                        sample,
                        sample[comparison],
                        weights,
                        cluster,
                        protocol["diagnostic_bootstrap_draws"],
                        protocol["seed"],
                    ),
                )
                group.append(row)
            for row, adjusted_p in zip(
                group[:3], holm([r["p_value"] for r in group[:3]])
            ):
                row["holm3_p"] = adjusted_p
            records.extend(group)
    csv(study.RESULTS / "pooling-sensitivity.csv", pd.DataFrame(records))
    category_scores = (
        test[test.origin == 75]
        .groupby(["category", "event", "model"])[
            ["brier_q", "brier_adjusted", "log_loss"]
        ]
        .mean()
        .groupby(["category", "model"])
        .mean()
        .reset_index()
    )
    csv(study.RESULTS / "category-scores-pooled-calibration.csv", category_scores)
    price = ev.read_all("prices").query("split == 'test'")
    tests = []
    for horizon, sample in price.groupby("horizon"):
        base = sample[sample.model == "Brownian"].set_index("ticker").null_crps
        for model, group in sample.groupby("model"):
            gain = base.loc[group.ticker].to_numpy() - group.crps.to_numpy()
            event_gain = pd.Series(gain).groupby(group.event.to_numpy()).mean()
            tests.append(
                dict(
                    test="CRPS gain",
                    horizon=horizon,
                    model=model,
                    **contrast(event_gain),
                )
            )
            coef, cov, df = clustered_regression(group, group.drift, group.change)
            se = np.sqrt(cov[1, 1])
            stat = coef[1] / se
            tests.append(
                dict(
                    test="Drift slope",
                    horizon=horizon,
                    model=model,
                    value=coef[1],
                    lo=coef[1] - t.ppf(0.975, df) * se,
                    hi=coef[1] + t.ppf(0.975, df) * se,
                    t=stat,
                    p_value=2 * t.sf(abs(stat), df),
                    events=df + 1,
                )
            )
    tests = pd.DataFrame(tests)
    tests["holm24_p"] = holm(tests.p_value)
    for _, group in tests.groupby("test"):
        tests.loc[group.index, "holm12_p"] = holm(group.p_value)
    csv(study.RESULTS / "price-multiplicity.csv", tests)
    csv(
        study.RESULTS / "price-category-counts.csv",
        price[price.model == "Brownian"]
        .groupby(["horizon", "category"])
        .agg(events=("event", "nunique"), contracts=("ticker", "nunique"))
        .reset_index(),
    )
    price_sensitivities(
        study, price, pd.read_csv(study.RESULTS / "contract-metadata.csv"), protocol
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument(
        "--root", type=Path, default=SOURCE / "studies/pooled-categories"
    )
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args()
    source, root = args.source.resolve(), args.root.resolve()
    protected = [
        source / folder
        for folder in (
            "marketstudy",
            "data",
            "results",
            "figs",
            "slides",
            "scripts",
            "tests",
        )
    ]
    protected += [source / relative for relative in list(COHORTS.values())[1:]]
    if (
        root == source
        or root in source.parents
        or any(root == p or p in root.parents or root in p.parents for p in protected)
    ):
        parser.error(
            "Use a dedicated study folder, outside the original source and data directories"
        )
    root.mkdir(parents=True, exist_ok=True)
    protocol_path = source / "studies/pooled-categories/protocol.json"
    protocol = json.loads(protocol_path.read_text())
    if root / "protocol.json" != protocol_path:
        write_json(root / "protocol.json", protocol)
    extension_path = source / "studies/pooled-categories/diagnostic-extension.json"
    write_json(
        root / "diagnostic-extension.json", json.loads(extension_path.read_text())
    )
    lock = json.loads((source / "scripts/source-lock.json").read_text())
    source_hashes = verify_source(source, lock)
    config, _ = configure(source, root, "Four-category pool")
    study = inject(source, root, config, [])
    manifest = dict(
        started_utc=datetime.now(timezone.utc).isoformat(),
        protocol_sha256=digest(root / "protocol.json"),
        source_sha256=source_hashes,
        diagnostic_extension_sha256=digest(root / "diagnostic-extension.json"),
        runner_sha256=digest(Path(__file__)),
        status="running",
    )
    write_json(root / "logs/pooled-run.json", manifest)
    print("Assembling and verifying the four frozen cohorts", flush=True)
    manifest.update(prepare(source, root, config))
    print(
        "Refitting pooled validation calibration and running original R1-R5", flush=True
    )
    importlib.import_module("marketstudy.evaluate").evaluate()
    print("Computing prespecified composition and dependence sensitivities", flush=True)
    sensitivities(study, protocol)
    if not args.skip_figures:
        print("Rendering the original scientific figures", flush=True)
        importlib.import_module("marketstudy.figures").render()
    manifest.update(
        status="complete", finished_utc=datetime.now(timezone.utc).isoformat()
    )
    manifest["result_sha256"] = {
        p.name: digest(p) for p in (root / "results").glob("*") if p.is_file()
    }
    write_json(root / "logs/pooled-run.json", manifest)
    print((study.RESULTS / "comparisons.csv").read_text(), flush=True)
    print((study.RESULTS / "selection.json").read_text(), flush=True)


if __name__ == "__main__":
    main()
