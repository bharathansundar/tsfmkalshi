"""Scientific regression checks against both the protocol and the saved run."""

import json
import math
import unittest
from datetime import datetime

import numpy as np
import pandas as pd
import pymupdf

from marketstudy import CFG, DATA, FM, MODELS, RESULTS, ROOT
from marketstudy.clock import maturity
from marketstudy.geometry import LEVELS, crps, probability
from marketstudy.inference import Clusters
from marketstudy.sample import align


class ClockTests(unittest.TestCase):
    def test_rule_schedule(self):
        self.assertIsNone(maturity("If a rocket launches before Apr 2, 2026", ""))
        self.assertEqual(
            maturity("Ranked first on Jul 1, 2026 at 10:00AM ET", ""),
            datetime.fromisoformat("2026-07-01T14:00:00Z").timestamp(),
        )
        self.assertEqual(
            maturity("share week of Oct 26, 2026", ""),
            datetime.fromisoformat("2026-11-02T05:00:00Z").timestamp(),
        )

    def test_future_quotes_never_change_prefix(self):
        book = pd.DataFrame({"ts": np.arange(101) * 3600, "bid": 0.12, "ask": 0.16, "volume": 1})
        first = align(book, 0, 360000, 360000)
        book.loc[book.ts > 180000, ["bid", "ask"]] = [0.75, 0.8]
        changed = align(book, 0, 360000, 360000)
        pd.testing.assert_frame_equal(first.iloc[:51], changed.iloc[:51])
        self.assertTrue((changed.quote_ts <= changed.time).all())
        book.loc[book.ts == 180000, "bid"] = 0.0
        self.assertIsNone(align(book, 0, 360000, 360000))


class ScoreTests(unittest.TestCase):
    def test_quantile_integrals(self):
        q = np.full(len(LEVELS), 2.0)
        self.assertAlmostEqual(crps(q, 5.0), 3.0)
        self.assertAlmostEqual(probability(np.zeros(len(LEVELS))), 0.5)

    def test_event_balancing(self):
        c = Clusters(["A", "A", "A", "B"])
        self.assertAlmostEqual(c.interval([0, 0, 0, 1])["value"], 0.5)


class PublishedRun(unittest.TestCase):
    def test_rank_and_temporal_split(self):
        contracts = pd.read_csv(DATA / "contracts.csv.gz")
        chosen = contracts[contracts.selected == 1]
        self.assertEqual(len(chosen), math.ceil(CFG["volume_fraction"] * len(contracts)))
        self.assertTrue(contracts.volume_fp.is_monotonic_decreasing)
        settled = pd.to_datetime(contracts.settlement_ts, format="mixed", utc=True)
        self.assertTrue(
            (
                (settled >= pd.Timestamp(CFG["window_start"]))
                & (settled < pd.Timestamp(CFG["window_end"]))
            ).all()
        )
        paths = pd.read_csv(DATA / "paths.csv.gz")
        self.assertTrue(set(paths.ticker) <= set(chosen.ticker))
        self.assertTrue(paths.groupby("event").split.nunique().eq(1).all())
        origins = paths[paths.step.isin(CFG["origins"])]
        self.assertTrue(origins.mid.notna().all())
        self.assertTrue((origins.quote_ts <= origins.time).all())
        val = contracts[contracts.event_ticker.isin(paths[paths.split == "validation"].event)]
        last = pd.to_datetime(val.settlement_ts, format="mixed", utc=True).max().timestamp()
        self.assertLess(last, origins[origins.split == "test"].time.min())

    def test_selection_and_headline(self):
        scores = pd.read_csv(RESULTS / "proper-scores.csv")
        h = scores.query("origin==75")
        choice = h[(h.split == "validation") & h.model.isin(FM)].set_index("model").brier_q.idxmin()
        self.assertEqual(
            choice, json.loads((RESULTS / "selection.json").read_text())["best_foundation"]
        )
        t = h[h.split == "test"].set_index("model")
        for r in pd.read_csv(RESULTS / "comparisons.csv").itertuples():
            self.assertAlmostEqual(
                r.value, 100 * (t.at[r.left, "brier_q"] - t.at[r.right, "brier_q"])
            )
            self.assertGreaterEqual(r.holm_p, r.p_value)
        prices = [pd.read_csv(RESULTS / f"prices-{m}.csv.gz") for m in MODELS[2:]]
        for df in prices:
            self.assertTrue(np.isfinite(df.crps).all())
            x = df[[f"q{u:.2f}" for u in LEVELS]].to_numpy()
            self.assertTrue((np.diff(x, axis=1) >= 0).all())
            expected = crps(x, np.log((df.p + df.change) / (1 - df.p - df.change)).to_numpy())
            np.testing.assert_allclose(df.crps, expected, atol=1e-9)

    def test_presentation_order(self):
        with (
            pymupdf.open(ROOT / "slides/main-template.pdf") as template,
            pymupdf.open(ROOT / "slides/presentation.pdf") as deck,
        ):
            self.assertEqual(len(deck), 24)
            for original, filled in zip(template, deck, strict=True):
                self.assertEqual(
                    original.get_text().splitlines()[0], filled.get_text().splitlines()[0]
                )
                self.assertNotIn("FIGURE TO PRODUCE", filled.get_text())
                self.assertNotIn("[answer]", filled.get_text())
            self.assertIn("19 / 19", deck[-1].get_text())


if __name__ == "__main__":
    unittest.main()
