"""Independent structural-RV checks; never trains a model or selects a forecast.

Run after structural forecasts have completed:
    python -m volatilitystudy.structural_audit --out studies/science-tech-volatility/results

The synthetic checks isolate joint paths, the observed initial quote, antithetic
Monte Carlo uncertainty, and inverse-transform integration. The saved-run checks
corrupt future inputs in memory and compare deterministic validation/test probes
with the saved forecasts. No input, checkpoint, or scientific result is changed.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import ndtr

from . import structural
from .data import FLOOR, HORIZONS


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def equal_prefixes(first, second):
    assert set(first) == set(second)
    for ticker in first:
        assert set(first[ticker]) == set(second[ticker])
        for key, value in first[ticker].items():
            np.testing.assert_array_equal(
                value, second[ticker][key], err_msg=f"{ticker}/{key}"
            )


def mocked_reader(tables):
    def read_csv(path, *args, **kwargs):
        return tables[Path(path).name].copy(deep=True)

    return read_csv


def synthetic_checks():
    """No real outcomes, optimizer, or trained checkpoint is used here."""
    checks = []
    base = pd.Timestamp("2026-01-01T00:00:00Z").timestamp()
    life = 158.0
    origin = base + 118 * 3600
    times = base + np.arange(100) * life * 3600 / 100
    prices = 0.2 + 0.004 * np.arange(100)
    prices[:2] = np.nan
    prices[20] = np.nan
    spreads = np.full(100, 0.02)
    spreads[20] = np.nan
    tables = {
        "paths.csv.gz": pd.DataFrame(
            dict(
                ticker="FIXTURE",
                time=times,
                mid=prices,
                spread=spreads,
                quote_ts=np.floor(times / 3600) * 3600,
            )
        ),
        "contracts.csv.gz": pd.DataFrame(
            [dict(ticker="FIXTURE", open_time="2026-01-01T00:00:00Z")]
        ),
        "hourly.csv.gz": pd.DataFrame(
            [dict(ticker="FIXTURE", ts=origin, bid=0.39, ask=0.41)]
        ),
        "targets.csv": pd.DataFrame(
            [
                dict(
                    ticker="FIXTURE",
                    split="validation",
                    horizon=6,
                    origin_ts=origin,
                    life_hours=life,
                    p=0.4,
                    target_rv=0.123,
                )
            ]
        ),
    }
    with patch.object(structural.pd, "read_csv", mocked_reader(tables)):
        before = structural.input_prefixes(Path("fixture"), Path("fixture-results"))
    corrupt = copy.deepcopy(tables)
    mask = corrupt["paths.csv.gz"].time > origin
    corrupt["paths.csv.gz"].loc[mask, ["mid", "spread"]] = 999.0
    corrupt["targets.csv"]["target_rv"] = 999.0
    with patch.object(structural.pd, "read_csv", mocked_reader(corrupt)):
        after = structural.input_prefixes(Path("fixture"), Path("fixture-results"))
    equal_prefixes(before, after)
    prefix = before["FIXTURE"]
    np.testing.assert_allclose(prefix["clock"][0], 0.02, rtol=0, atol=1e-12)
    assert prefix["price"][-1] == 0.4
    assert np.isfinite(prefix["price"]).all() and np.isfinite(prefix["spread"]).all()
    assert prefix["clock"][-1] == 118 / life
    checks.append(
        "Synthetic prefix uses mid column, crops initial gaps, forward-fills interior gaps, appends the actual origin quote, and ignores future quotes/targets"
    )

    # A frozen information clock and no future shocks leave each conditional
    # future path constant. Its entire RV is the first change from observed p0.
    # Independent marginal draws or replacing observed p0 with latent p0 fail.
    normals = np.zeros((4, 49))
    normals[:, 0] = [0.25, 0.75, 1.25, 2.0]

    class FixedNormals:
        def standard_normal(self, shape):
            assert shape == normals.shape
            return normals.copy()

    simple = dict(
        price=np.full(8, 0.5),
        spread=np.zeros(8),
        clock=np.full(8, 0.75),
        life_hours=np.inf,
        origin_ts=0.0,
    )
    remaining = 0.4
    observation_noise = remaining * (0.005 * np.sqrt(2 * np.pi)) ** 2
    posterior_variance = 1 / (1 / 1.6 + 8 / observation_noise)
    z = np.r_[normals[:, 0], -normals[:, 0]]
    constant_quote = ndtr(np.sqrt(posterior_variance) * z / np.sqrt(remaining))
    rv = (constant_quote - 0.5) ** 2
    pairs = (rv[:4] + rv[4:]) / 2
    expected_mean = rv.mean()
    expected_se = pairs.std(ddof=1) / np.sqrt(4)
    with patch.object(structural, "MC_DRAWS", 8), patch.object(
        structural.np.random, "default_rng", return_value=FixedNormals()
    ):
        result = structural.brownian(simple)
    for h in HORIZONS:
        np.testing.assert_allclose(
            result[h], [expected_mean, expected_se], rtol=1e-11, atol=1e-15
        )
    assert expected_mean > 0
    checks.append(
        "Closed-form constant-path fixture verifies observed first-quote baseline, joint path dependence and antithetic-pair Monte Carlo standard errors"
    )

    import torch

    torch.set_num_threads(2)

    class KnownQuantiles:
        def summary(self, inputs):
            return torch.zeros((len(inputs), 16), dtype=torch.float32)

        def __call__(self, summary, condition):
            q = 0.01 * structural.QUANTILES**2
            return torch.tensor(
                np.log1p(q[::-1].copy() / structural.RV_SCALE), dtype=torch.float32
            )

    engine = object.__new__(structural.GBC)
    engine.net = KnownQuantiles()
    finite = dict(
        price=np.linspace(0.25, 0.4, 8),
        spread=np.full(8, 0.02),
        clock=np.linspace(0.1, 0.74, 8),
        life_hours=240.0,
        origin_ts=0.0,
    )
    result = engine.predict(finite)
    expected_q = 0.01 * structural.QUANTILES**2
    for h, (mean, q) in result.items():
        np.testing.assert_allclose(q, expected_q, rtol=1e-6, atol=1e-9)
        levels = np.r_[0.0, structural.QUANTILES, 1.0]
        values = np.r_[q[0], q, q[-1]]
        integrated = sum(
            (levels[i + 1] - levels[i]) * (values[i + 1] + values[i]) / 2
            for i in range(len(levels) - 1)
        )
        np.testing.assert_allclose(mean, max(integrated, FLOOR), rtol=0, atol=1e-15)
        assert 0 <= q.min() <= q.max() <= h
    checks.append(
        "Known log-RV quantiles are sorted, inverse-transformed and integrated on the RV scale with constant tails; no marginal-hour quantiles are added"
    )

    first = structural.synthetic_batch(np.random.default_rng(91), 128)
    second = structural.synthetic_batch(np.random.default_rng(91), 128)
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a, b)
    patches, condition, target, tau = first
    hours = condition[:, 1] * np.exp(10 * condition[:, 2])
    h = np.array(HORIZONS)[np.abs(hours[:, None] - np.array(HORIZONS)).argmin(axis=1)]
    np.testing.assert_allclose(hours, h, rtol=2e-6, atol=2e-5)
    assert patches.shape == (128, 8, 5) and condition.shape == (128, 4)
    assert np.isfinite(patches).all() and np.isfinite(condition).all()
    assert ((tau > 0) & (tau < 1)).all()
    assert (np.expm1(target) * structural.RV_SCALE <= h).all() and (target >= 0).all()
    checks.append(
        "Fixed-seed synthetic simulator is deterministic, uses 8-by-5 patches, encodes identifiable hourly horizon/duration, and produces bounded nonnegative RV targets"
    )
    return checks


def saved_run_checks(repo, out):
    paths = pd.read_csv(repo / "data/paths.csv.gz")
    hourly = pd.read_csv(repo / "data/hourly.csv.gz")
    contracts = pd.read_csv(repo / "data/contracts.csv.gz", keep_default_na=False)
    panel = pd.read_csv(out / "targets.csv")
    inputs = {
        name: digest(repo / name)
        for name in ["data/paths.csv.gz", "data/hourly.csv.gz", "data/contracts.csv.gz"]
    }
    prefixes = structural.input_prefixes(repo, out)
    scored = panel[panel.split.isin(["validation", "test"])]
    assert set(prefixes) == set(scored.ticker)
    origins = scored.groupby("ticker").origin_ts.first()
    contract_index = contracts.set_index("ticker")
    for ticker, rows in scored.groupby("ticker"):
        prefix = prefixes[ticker]
        assert rows.origin_ts.nunique() == 1 and rows.p.nunique() == 1
        assert prefix["price"][-1] == rows.p.iloc[0]
        opened = pd.Timestamp(contract_index.loc[ticker, "open_time"]).timestamp()
        assert (rows.target_end_ts < opened + rows.life_hours * 3600).all()
        assert (
            prefix["clock"] * prefix["life_hours"] * 3600 + opened
            <= prefix["origin_ts"] + 1e-6
        ).all()
    train_end = panel.loc[panel.split == "train", "target_end_ts"].max()
    validation_start = scored.loc[scored.split == "validation", "origin_ts"].min()
    assert train_end < validation_start
    val_tickers = set(scored.loc[scored.split == "validation", "ticker"])
    val_events = set(contracts.loc[contracts.ticker.isin(val_tickers), "event_ticker"])
    all_validation_siblings = contracts[contracts.event_ticker.isin(val_events)]
    val_settlement = (
        pd.to_datetime(
            all_validation_siblings.settlement_ts, format="ISO8601", utc=True
        )
        .max()
        .timestamp()
    )
    test_start = scored.loc[scored.split == "test", "origin_ts"].min()
    assert val_settlement < test_start

    corrupted_paths, corrupted_hourly = paths.copy(deep=True), hourly.copy(deep=True)
    for ticker, origin in origins.items():
        for frame, timecol, cols in [
            (corrupted_paths, "time", ["mid", "spread", "volume"]),
            (corrupted_hourly, "ts", ["bid", "ask", "volume"]),
        ]:
            mask = (frame.ticker == ticker) & (frame[timecol] > origin)
            frame.loc[mask, [c for c in cols if c in frame]] = 12345.0
    corrupted_contracts = contracts.copy(deep=True)
    corrupted_contracts["result"] = "UNUSABLE_FUTURE_LABEL"
    corrupted_panel = panel.copy(deep=True)
    corrupted_panel["target_rv"] = 12345.0
    tables = {
        "paths.csv.gz": corrupted_paths,
        "hourly.csv.gz": corrupted_hourly,
        "contracts.csv.gz": corrupted_contracts,
        "targets.csv": corrupted_panel,
    }
    with patch.object(structural.pd, "read_csv", mocked_reader(tables)):
        corrupted = structural.input_prefixes(repo, out)
    equal_prefixes(prefixes, corrupted)

    forecasts = pd.read_csv(out / "forecast-structural.csv")
    expected = set(map(tuple, scored[["ticker", "horizon"]].to_numpy()))
    for model in ["Brownian", "GBC"]:
        f = forecasts[forecasts.model == model]
        assert not f.duplicated(["ticker", "horizon"]).any()
        assert expected.issubset(set(map(tuple, f[["ticker", "horizon"]].to_numpy())))
        assert np.isfinite(f.prediction).all() and (f.prediction > 0).all()
        assert (f.prediction <= f.horizon).all()
    import torch

    torch.set_num_threads(2)
    checkpoint = torch.load(
        out / "gbc-volatility.pt", map_location="cpu", weights_only=True
    )
    assert (
        checkpoint["simulations"] == 1_000_000 and checkpoint["seed"] == structural.SEED
    )
    assert checkpoint["scale"] == structural.RV_SCALE
    assert checkpoint["target"] == "log1p(hourly realized variance / 0.001)"
    engine = structural.GBC(out)
    quantiles = pd.read_csv(out / "quantiles-GBC.csv.gz")
    qcols = [f"q{level:.2f}" for level in structural.QUANTILES]
    assert not quantiles.duplicated(["ticker", "horizon"]).any()
    for r in quantiles.itertuples(index=False):
        values = quantiles.loc[
            (quantiles.ticker == r.ticker) & (quantiles.horizon == r.horizon), qcols
        ].to_numpy()[0]
        assert np.isfinite(values).all() and (np.diff(values) >= 0).all()
        assert 0 <= values.min() <= values.max() <= r.horizon
        integrated = np.trapezoid(
            np.r_[values[0], values, values[-1]], np.r_[0, structural.QUANTILES, 1]
        )
        saved = forecasts[
            (forecasts.model == "GBC")
            & (forecasts.ticker == r.ticker)
            & (forecasts.horizon == r.horizon)
        ]
        assert len(saved) == 1
        np.testing.assert_allclose(
            saved.prediction.iloc[0], max(integrated, FLOOR), rtol=1e-11, atol=1e-14
        )

    probes = [
        sorted(scored.loc[scored.split == split, "ticker"].unique())[0]
        for split in ["validation", "test"]
    ]
    for ticker in probes:
        first_bm, second_bm = structural.brownian(
            prefixes[ticker]
        ), structural.brownian(corrupted[ticker])
        assert first_bm == second_bm
        first_gbc, second_gbc = engine.predict(prefixes[ticker]), engine.predict(
            corrupted[ticker]
        )
        for h in HORIZONS:
            np.testing.assert_array_equal(first_gbc[h][1], second_gbc[h][1])
            assert first_gbc[h][0] == second_gbc[h][0]
            for model, prediction in [
                ("Brownian", first_bm[h][0]),
                ("GBC", first_gbc[h][0]),
            ]:
                saved = forecasts[
                    (forecasts.model == model)
                    & (forecasts.ticker == ticker)
                    & (forecasts.horizon == h)
                ]
                assert len(saved) == 1
                np.testing.assert_allclose(
                    prediction, saved.prediction.iloc[0], rtol=1e-11, atol=1e-14
                )
            saved_q = quantiles[
                (quantiles.ticker == ticker) & (quantiles.horizon == h)
            ][qcols].to_numpy()[0]
            np.testing.assert_allclose(first_gbc[h][1], saved_q, rtol=1e-11, atol=1e-14)
    assert inputs == {name: digest(repo / name) for name in inputs}
    return dict(
        prefix_contracts=len(prefixes),
        scored_rows=len(scored),
        validation_and_test_probes=probes,
        earliest_validation_origin_utc=datetime.fromtimestamp(
            validation_start, timezone.utc
        ).isoformat(),
        latest_training_target_utc=datetime.fromtimestamp(
            train_end, timezone.utc
        ).isoformat(),
        latest_validation_sibling_settlement_utc=datetime.fromtimestamp(
            val_settlement, timezone.utc
        ).isoformat(),
        earliest_test_origin_utc=datetime.fromtimestamp(
            test_start, timezone.utc
        ).isoformat(),
        input_sha256=inputs,
        checkpoint_sha256=digest(out / "gbc-volatility.pt"),
        checks=[
            "All structural prefixes end at the hourly origin and use its actual observed quote",
            "Training RV targets precede validation origins; validation sibling settlements precede test origins",
            "All scored structural targets precede scheduled maturity and have matching candidate keys",
            "Corrupting every future normalized/hourly quote, future RV target and settlement label leaves every model input identical",
            "Saved GBC quantiles independently reproduce every aggregate mean forecast",
            "Validation and test structural forecasts are deterministic, match saved forecasts and survive future-data corruption",
            "GBC checkpoint records exactly one million synthetic simulations and the expected new RV target/scale",
            "Source inputs remain byte-identical after this read-only audit",
        ],
    )


def run(repo, out, report_path=None):
    source_hash = digest(Path(structural.__file__))
    synthetic = synthetic_checks()
    saved = saved_run_checks(repo.resolve(), out.resolve())
    assert source_hash == digest(Path(structural.__file__))
    report = dict(
        status="PASS",
        recorded_utc=datetime.now(timezone.utc).isoformat(),
        scope="Read-only structural forecast audit; no training, model selection, or test-score computation",
        structural_sha256=source_hash,
        auditor_sha256=digest(Path(__file__)),
        synthetic_checks=synthetic,
        saved_run=saved,
    )
    destination = report_path or out / "structural-audit.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    run(args.repo, args.out, args.report)


if __name__ == "__main__":
    main()
