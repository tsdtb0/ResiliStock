"""跨年度回测的时间边界、选品和配对结果。无需下载原始交易。"""
import json
from copy import deepcopy
from unittest import TestCase

import pandas as pd

from src.data import clean, prepare
from src.window_study import PUBLISHED, ROOT, compare_windows, prior_config


class WindowStudy(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = json.loads((PUBLISHED / "run.json").read_text(encoding="utf-8"))
        cls.folder = ROOT / "examples/prior_year"
        cls.early = pd.read_csv(cls.folder / "runs.csv")
        cls.reference = pd.read_csv(PUBLISHED / "runs.csv")

    def test_date_shift_preserves_split_lengths_and_settings(self):
        original = deepcopy(self.meta["config"])
        prior = prior_config(self.meta["config"])
        expected = dict(original, start="2009-12-01", validation="2010-06-01",
                        test="2010-08-01", end="2010-11-30")
        self.assertEqual(self.meta["config"], original)
        self.assertEqual(prior, expected)
        for cfg in (original, prior):
            edges = pd.to_datetime([cfg[k] for k in ("start", "validation", "test", "end")])
            days = (edges[1:] - edges[:-1]).days.tolist()
            days[-1] += 1
            self.assertEqual(days, [182, 61, 122])
        self.assertLess(prior["end"], original["start"])

    def test_future_bestseller_cannot_change_cohort(self):
        cfg = dict(prior_config(self.meta["config"]), n_sku=2, min_active_days=1)
        rows = [
            ("2009-11-30", "10100", 5000),
            ("2009-12-01", "10101", 10),
            ("2010-05-31", "10102", 20),
            ("2010-06-01", "10101", 1),
            ("2010-08-01", "10102", 1),
            ("2010-11-30", "10102", 1),
            ("2010-12-01", "10103", 5000),
        ]

        def cohort(data):
            raw = pd.DataFrame(data, columns=["InvoiceDate", "StockCode", "Quantity"])
            sales, log = clean(raw.assign(Invoice="1", Price=1.), cfg)
            self.assertEqual(log["out_of_window"], 2)
            return prepare(sales, cfg)[3]

        before = cohort(rows)
        self.assertEqual(before.index.tolist(), ["10102", "10101"])
        future = [("2010-06-01", "10104", 100000), ("2010-10-02", "10101", 50000)]
        pd.testing.assert_frame_equal(before, cohort(rows + future))

    def test_saved_outputs_reconcile(self):
        info = json.loads((self.folder / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(info["source_sha256"], self.meta["source_sha256"])
        self.assertEqual(info["config"], prior_config(self.meta["config"]))
        self.assertEqual((info["scenes"], info["budgets"], info["repeats"]), (["S1", "S4"], [.75], 30))
        self.assertEqual(len(self.early), 180)
        seed = info["config"]["seed"]
        stats = compare_windows(self.early.sample(frac=1, random_state=7),
                                self.reference, range(seed, seed + 30))
        saved = pd.read_csv(self.folder / "comparison.csv")
        self.assertEqual(len(saved), 30)
        pd.testing.assert_frame_equal(stats, saved, atol=1e-8, rtol=0)
        audit = pd.read_csv(self.folder / "audit.csv")
        self.assertEqual(len(audit), 6)
        self.assertTrue(audit.errors.eq(0).all())

    def test_pairing_direction_and_units(self):
        seeds = sorted(self.early.seed.unique())[:3]
        early = self.early.copy()
        early.loc[early.policy == "P3", "total_cost"] += 1
        early.loc[early.policy == "P3", "fill"] += .02
        stats = compare_windows(early, self.early, seeds)
        for metric, expected in (("total_cost", 1), ("fill", 2)):
            rows = stats[(stats.comparison == "P3-P1") & (stats.metric == metric)]
            self.assertEqual(len(rows), 2)
            for col in ("prior_minus_published", "prior_minus_published_low", "prior_minus_published_high"):
                self.assertTrue((rows[col] - expected).abs().lt(1e-8).all())

    def test_missing_duplicate_or_unpaired_demand_fails(self):
        seeds = sorted(self.early.seed.unique())[:3]
        corrupt = self.early.copy()
        corrupt.loc[0, "demand"] += 1
        for invalid in (corrupt, self.early.iloc[1:], pd.concat([self.early, self.early.iloc[:1]])):
            with self.assertRaises(ValueError):
                compare_windows(invalid, self.reference, seeds)
