"""Independently check pooled arithmetic, pairing, and validation-only fitting."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import ttest_1samp

from replicate import configure, digest, inject, verify_source, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--root", type=Path, default=source / "studies/pooled-categories"
    )
    args = parser.parse_args()
    root = args.root.resolve()
    lock = json.loads((source / "scripts/source-lock.json").read_text())
    verify_source(source, lock)
    config, _ = configure(source, root, "Four-category pool")
    study = inject(source, root, config, [])
    ev = importlib.import_module("marketstudy.evaluate")
    manifest = json.loads((root / "logs/pooled-run.json").read_text())
    assert manifest["status"] == "complete"
    for relative, expected in manifest["input_sha256"].items():
        assert digest(source / relative.replace("\\", "/")) == expected
    for name, expected in manifest["result_sha256"].items():
        assert digest(root / "results" / name) == expected

    raw = ev.read_all("outcomes")
    recal = pd.read_csv(root / "results/pooled-calibration.csv")
    predictions = pd.read_csv(root / "results/pooled-test-predictions.csv.gz")
    scores = pd.read_csv(root / "results/proper-scores.csv")
    raw = pd.concat(
        [raw, raw[raw.model == "Brownian"].assign(model="Market", q=lambda d: d.p)]
    )
    for row in recal.itertuples():
        target = predictions[
            (predictions.model == row.model) & (predictions.origin == row.origin)
        ]
        expected = expit(row.intercept + row.slope * logit(target.q.clip(0.001, 0.999)))
        np.testing.assert_allclose(target.adjusted, expected, atol=1e-12, rtol=1e-12)
    for row in scores[scores.split == "test"].itertuples():
        target = predictions[
            (predictions.model == row.model) & (predictions.origin == row.origin)
        ]
        independent = ((target.q - target.y) ** 2).groupby(target.event).mean().mean()
        np.testing.assert_allclose(row.brier_q, independent, atol=1e-12)
    primary = predictions[predictions.origin == 75]
    event_loss = (
        primary.assign(loss=lambda d: (d.q - d.y) ** 2)
        .groupby(["event", "model"])
        .loss.mean()
        .unstack()
    )
    for row in pd.read_csv(root / "results/comparisons.csv").itertuples():
        delta = 100 * (event_loss[row.left] - event_loss[row.right])
        statistic, probability = ttest_1samp(delta, 0)
        np.testing.assert_allclose(
            [row.value, row.t, row.p_value],
            [delta.mean(), statistic, probability],
            atol=1e-12,
        )
    sensitivity = pd.read_csv(root / "results/pooling-sensitivity.csv")
    event_deltas = pd.read_csv(root / "results/event-loss-differences.csv")
    for row in sensitivity[sensitivity.view == "Equal category weight"].itertuples():
        np.testing.assert_allclose(
            row.value,
            event_deltas.groupby("category")[row.comparison].mean().mean(),
            atol=1e-12,
        )

    # Adversarial held-out outcomes cannot alter validation selection or any map.
    original_read, original_results = ev.read_all, ev.RESULTS
    frozen_outcomes = original_read("outcomes")

    def altered(kind):
        assert kind == "outcomes"
        altered_rows = frozen_outcomes.copy()
        held_out = altered_rows.split == "test"
        altered_rows.loc[held_out, "y"] = 1 - altered_rows.loc[held_out, "y"]
        return altered_rows

    key = ["ticker", "origin", "model"]
    (root / ".cache").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="pooled-verification-", dir=root / ".cache"
    ) as temp:
        try:
            ev.RESULTS = Path(temp)
            ev.read_all = lambda kind: frozen_outcomes.copy()
            before, best_before, path_before = ev.outcome_scores()
            ev.read_all = altered
            after, best_after, path_after = ev.outcome_scores()
        finally:
            ev.read_all, ev.RESULTS = original_read, original_results
    assert best_before == best_after and path_before == path_after
    np.testing.assert_array_equal(
        before.set_index(key).sort_index().adjusted,
        after.set_index(key).sort_index().adjusted,
    )
    assert not before.y.equals(after.y)

    price = ev.read_all("prices").query("split == 'test'")
    saved = pd.read_csv(root / "results/price-test.csv")
    diagnostic = pd.read_csv(root / "results/price-sensitivity.csv")
    for row in saved.itertuples():
        rows = price[(price.model == row.model) & (price.horizon == row.horizon)]
        base = (
            price[(price.model == "Brownian") & (price.horizon == row.horizon)]
            .set_index("ticker")
            .null_crps
        )
        own_mean = rows.crps.groupby(rows.event).mean().mean()
        base_mean = (
            pd.Series(base.loc[rows.ticker].to_numpy())
            .groupby(rows.event.to_numpy())
            .mean()
            .mean()
        )
        np.testing.assert_allclose(row.value, 1 - own_mean / base_mean, atol=1e-12)
        check = diagnostic[
            (diagnostic.view == "All events")
            & (diagnostic.cluster == "event")
            & (diagnostic.model == row.model)
            & (diagnostic.horizon == row.horizon)
        ]
        np.testing.assert_allclose(
            check[check.test == "CRPS gain"].skill.iloc[0], row.value, atol=1e-12
        )
        slope = check[check.test == "Drift slope"].iloc[0]
        np.testing.assert_allclose(
            [slope.value, slope.lo, slope.hi],
            [row.slope, row.slope_lo, row.slope_hi],
            atol=1e-10,
        )

    spec = importlib.util.spec_from_file_location(
        "pooled_upstream_tests", source / "tests/test_study.py"
    )
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    suite = unittest.TestSuite()
    for name in ["ClockTests", "ScoreTests"]:
        suite.addTests(
            unittest.defaultTestLoader.loadTestsFromTestCase(getattr(upstream, name))
        )
    suite.addTest(upstream.PublishedRun("test_selection_and_headline"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    assert result.wasSuccessful()
    report = dict(
        status="passed",
        input_hashes=len(manifest["input_sha256"]),
        saved_result_hashes=len(manifest["result_sha256"]),
        original_scientific_tests=result.testsRun,
        independent_outcome_and_price_arithmetic=True,
        equal_category_estimates_verified=True,
        corrupted_test_labels_leave_selection_and_calibration_unchanged=True,
    )
    write_json(root / "logs/verification.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
