"""固定组只用两期训练交易筛选，验证和测试销量不能影响入选资格。"""
import json
from unittest import TestCase

import pandas as pd

from src.fixed_cohort import ROOT, select_cohort, selection_changes, window_sales
from src.window_study import compare_windows, prior_config


class FixedCohort(TestCase):
    def setUp(self):
        cfg = json.loads((ROOT / "config/base.json").read_text(encoding="utf-8"))
        self.late = dict(cfg, min_active_days=2, n_sku=3)
        self.early = prior_config(self.late)

    def sales(self, late_codes):
        rows = []
        for cfg, codes in ((self.early, "abcde"), (self.late, late_codes)):
            for day in pd.date_range(cfg["start"], periods=2):
                for sku in codes:
                    # 将第二期排名逆转，避免误按第二期收入选择。
                    value = 10 - "abcde".index(sku)
                    rows.append((day, sku, 1, value if cfg == self.early else 20 - value))
        return pd.DataFrame(rows, columns=["date", "sku", "qty", "revenue"])

    def test_earliest_cohort_has_priority(self):
        table, counts = select_cohort(self.sales("abce"), self.early, self.late)
        self.assertEqual(counts["rule"], "original")
        self.assertEqual(table.loc[table.selected, "sku"].tolist(), ["a", "c", "e"])

    def test_retention_and_no_validation_or_test_leak(self):
        data = self.sales("abde")
        data.loc[len(data)] = [pd.Timestamp(self.late["start"]), "c", 1, 999]
        table, counts = select_cohort(data, self.early, self.late)
        self.assertEqual(counts["rule"], "retrospective")
        self.assertEqual(table.loc[table.selected, "sku"].tolist(), ["a", "b", "e"])
        self.assertEqual(table.set_index("sku").loc["c", "late_days"], 1)
        for cfg in (self.early, self.late):
            for field in ("validation", "test", "end"):
                data.loc[len(data)] = [pd.Timestamp(cfg[field]), "c", 90000, 1e9]
        again, summary = select_cohort(data, self.early, self.late)
        pd.testing.assert_frame_equal(again, table)
        self.assertEqual(summary, counts)
        for cfg in (self.early, self.late):
            subset = window_sales(data, cfg, table.loc[table.selected, "sku"])
            self.assertTrue(subset.date.between(cfg["start"], cfg["end"]).all())
            self.assertEqual(set(subset.sku), set("abe"))

    def test_missing_prices_do_not_get_imputed(self):
        with self.assertRaisesRegex(ValueError, "商品不足"):
            select_cohort(self.sales("ab"), self.early, self.late)

    def test_frozen_membership_and_per_window_outputs(self):
        folder = ROOT / "examples/fixed_cohort"
        members = pd.read_csv(folder / "cohort.csv", dtype={"sku": str})
        selected = set(members.loc[members.selected, "sku"])
        self.assertEqual(len(selected), 30)
        self.assertTrue(members.loc[members.selected, "eligible"].all())
        original = members[members.original]
        self.assertEqual((len(original), original.late_days.eq(0).sum(),
                          original.late_days.between(1, 11).sum()), (30, 6, 6))
        products = pd.read_csv(folder / "products.csv", dtype={"sku": str})
        meta = json.loads((folder / "study.json").read_text(encoding="utf-8"))
        for key, days in (("early", "early_days"), ("late", "late_days")):
            items = products[products.window == key].set_index("sku")
            self.assertEqual(len(items), 30)
            self.assertEqual(set(items.index), selected)
            self.assertTrue((items.active == members.set_index("sku").loc[items.index, days]).all())
            self.assertTrue((items.reference_price - items.train_revenue / items.units).abs().le(.000051).all())
            self.assertTrue(items.model.isin(meta["windows"][key]["forecast_models"]).all())
        audit = pd.read_csv(folder / "audit.csv")
        self.assertEqual(audit.groupby("window").size().to_dict(), {"early": 6, "late": 6})
        self.assertTrue(audit.errors.eq(0).all())

    def test_saved_paired_uncertainty(self):
        folder = ROOT / "examples/fixed_cohort"
        data = pd.read_csv(folder / "runs.csv")
        frames = [data[data.window == name] for name in ("early", "late")]
        self.assertEqual(list(map(len, frames)), [180, 180])
        seeds = sorted(data.seed.unique())
        self.assertEqual(len(seeds), 30)
        stats = compare_windows(*frames, seeds).rename(
            columns=lambda s: s.replace("prior", "early").replace("published", "late"))
        for name, frame in (("comparison", stats), ("selection_changes", selection_changes(frames, seeds))):
            pd.testing.assert_frame_equal(pd.read_csv(folder / f"{name}.csv"), frame,
                                          atol=1e-8, rtol=0)
