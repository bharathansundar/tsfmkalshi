"""Independent source-data arithmetic and adversarial future-input checks."""

from pathlib import Path
import argparse
import copy
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from .data import load_histories, FLOOR


def run(repo, out, weights_path=None):
    panel = pd.read_csv(out / "targets.csv")
    histories = load_histories(out)
    hourly = pd.read_csv(repo / "data/hourly.csv.gz")
    contracts = pd.read_csv(
        repo / "data/contracts.csv.gz", keep_default_na=False
    ).set_index("ticker")
    checks = []
    max_error = 0.0
    for ticker, rows in panel.groupby("ticker"):
        b = (
            hourly[hourly.ticker == ticker]
            .sort_values("ts")
            .drop_duplicates("ts")
            .set_index("ts")
        )
        for r in rows.itertuples():
            ts = r.origin_ts + np.arange(r.horizon + 1) * 3600
            bsub = b.loc[ts]
            assert ((bsub.bid > 0) & (bsub.ask < 1) & (bsub.bid <= bsub.ask)).all()
            mid = ((bsub.bid + bsub.ask) / 2).to_numpy()
            rv = sum((mid[i] - mid[i - 1]) ** 2 for i in range(1, len(mid)))
            max_error = max(max_error, abs(rv - r.target_rv))
            assert (
                ts[-1] < pd.Timestamp(contracts.loc[ticker, "close_time"]).timestamp()
            )
            assert r.feature_max_ts <= r.origin_ts <= r.scheduled_origin_ts
    assert max_error < 1e-12
    checks.append(
        "Every scored variance target independently matches the original hourly midpoint changes and ends before actual market close"
    )
    tr = pd.read_csv(out / "benchmark-training.csv.gz")
    assert set(tr.event).issubset(
        set(panel.loc[panel.split == "train", "event"])
        | {h["event"] for h in histories.values() if h["split"] == "train"}
    )
    for r in tr.itertuples():
        hist = histories[r.ticker]
        assert hist["split"] == "train"
        endpoint = hist["timestamps"][r.end + r.horizon // 3 - 1]
        assert (
            endpoint < pd.Timestamp(contracts.loc[r.ticker, "close_time"]).timestamp()
        )
    checks.append(
        "Every market-benchmark level-fit window belongs to a training event and precedes close"
    )
    chosen = json.loads((out / "validation-selection.json").read_text())
    assert (
        chosen["protocol_sha256"]
        == hashlib.sha256((out.parent / "protocol.json").read_bytes()).hexdigest()
    )
    ranking = pd.read_csv(out / "validation-ranking.csv")
    f = pd.read_csv(out / "all-calibrated-forecasts.csv.gz")
    for r in ranking.itertuples():
        v = f[
            (f.candidate == r.candidate) & (f.split == "validation") & (f.horizon == 6)
        ].copy()
        loss = np.log(v.prediction) + v.target_rv / v.prediction
        score = v.assign(loss=loss).groupby("event").loss.mean().mean()
        assert abs(score - r.validation_qlike) < 1e-8
    assert (
        chosen["chosen"]["benchmark"]
        == ranking[ranking.family == "benchmark"]
        .sort_values("validation_qlike")
        .iloc[0]
        .candidate
    )
    for name in ["Brownian", "Chronos-2", "TabPFN-TS", "GBC"]:
        assert (
            chosen["chosen"][name]
            == ranking[ranking.model == name]
            .sort_values("validation_qlike")
            .iloc[0]
            .candidate
        )
    checks.append(
        "All selection scores and frozen winners independently reproduce using validation events only"
    )
    for model in ["Chronos-2", "TabPFN-TS"]:
        q = pd.read_csv(out / f"quantiles-{model}.csv.gz")
        p = pd.read_csv(out / f"forecast-{model}.csv")
        levels = np.array([float(c[1:]) for c in q if c.startswith("q")])
        array = q[[f"q{x:.2f}" for x in levels]].to_numpy()
        means = np.trapezoid(
            np.c_[array[:, 0], array, array[:, -1]], np.r_[0, levels, 1], axis=1
        )
        np.testing.assert_allclose(means, q.predicted_rv, atol=1e-12, rtol=1e-12)
        for row in p.itertuples():
            block = q[
                (q.ticker == row.ticker)
                & (q["transform"] == row.variant)
                & (q.block_ahead <= row.horizon // 3)
            ]
            assert abs(max(block.predicted_rv.sum(), FLOOR) - row.prediction) < 1e-12
    checks.append(
        "Saved marginal variance quantiles reproduce all aggregate point forecasts"
    )
    if weights_path is not None:
        import torch
        from .forecast import Chronos, TabPFN

        torch.set_num_threads(2)
        ticker = sorted(f.loc[f.split == "validation", "ticker"].unique())[0]
        h = histories[ticker]
        changed = copy.deepcopy(h)
        for key in ["rv", "price", "spread", "volume"]:
            changed[key][96:] = 12345.0
        for name, cls in [("Chronos-2", Chronos), ("TabPFN-TS", TabPFN)]:
            engine = cls(weights_path)
            for transform in ["raw", "log"]:
                a = engine.predict(h, transform)
                b = engine.predict(changed, transform)
                np.testing.assert_array_equal(a, b)
                saved = pd.read_csv(out / f"quantiles-{name}.csv.gz")
                saved = saved[
                    (saved.ticker == ticker) & (saved["transform"] == transform)
                ]
                cols = [c for c in saved if c.startswith("q")]
                np.testing.assert_allclose(
                    a, saved[cols].to_numpy(), atol=1e-10, rtol=1e-8
                )
        checks.append(
            "Recomputed foundation forecasts match saved predictions and are exactly unchanged after corrupting every future volatility/price/spread/volume input"
        )
    result = dict(
        status="PASS",
        checks=checks,
        scored_rows=len(panel),
        max_target_arithmetic_error=max_error,
    )
    (out / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    if weights_path is not None:
        # Preserve expensive inference checks when a later report-only run
        # regenerates the lightweight source-data audit.
        (out / "inference-audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--weights", type=Path)
    a = p.parse_args()
    run(a.repo, a.out, a.weights)
