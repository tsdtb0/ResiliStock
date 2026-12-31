"""冻结选品的时间边界、零历史规则与已发布回放。"""
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase

import numpy as np
import pandas as pd

from src.data import prepare_frozen_cohort
from src.experiment import compute_from_sales
from src.forecast import validate
from src.frozen_cohort import CONTRASTS, EARLY, PUBLISHED, ROOT, status_summary
from src.planning import market
from src.simulation import simulate
from src.window_study import compare_windows


class FrozenPreparation(TestCase):
    def setUp(self):
        cfg = json.loads((PUBLISHED / "run.json").read_text(encoding="utf-8"))["config"]
        self.cfg = dict(cfg, n_sku=3)
        self.frozen = pd.DataFrame({"sku": ["20001", "20002", "20003"],
                                    "reference_price": [4., 5., 6.]})
        days = pd.date_range(cfg["start"], cfg["end"])
        self.revival = pd.Timestamp(cfg["test"]) + pd.Timedelta(days=7)
        rows = [(day, "20001", 30, 300.) for day in days]
        rows += [(day, "99999", 999, 9999.) for day in days]
        rows += [(days[0], "20002", 2, 10.), (days[1], "20002", 1, 8.)]
        rows += [(day, "20003", 5, 900.) for day in days if day >= self.revival]
        self.sales = pd.DataFrame(rows, columns=["date", "sku", "qty", "revenue"])

    def prepare(self, sales):
        return prepare_frozen_cohort(sales, self.cfg, self.frozen)

    def test_calendar_prices_and_cutoffs(self):
        days, val, test, sku, y, daily = self.prepare(self.sales)
        self.assertEqual(sku.index.tolist(), self.frozen.sku.tolist())
        self.assertEqual(sku.training_status.tolist(), ["qualified", "low_activity", "zero"])
        self.assertEqual(sku.reference_price.tolist(), [10., 6., 6.])
        self.assertEqual(sku.price_source.tolist(), ["late_train", "late_train", "early_train_carry"])
        self.assertEqual(y.shape, (len(days), 3))
        self.assertEqual(len(daily), len(days) * 3)
        self.assertFalse(daily.duplicated(["date", "sku"]).any())
        self.assertEqual(y[:test, 2].sum(), 0)
        self.assertEqual(sku.loc["20003", ["active", "units", "train_revenue", "mean", "sd",
                                           "abc", "xyz"]].tolist(), [0, 0, 0, 0, 0, "C", "U"])
        self.assertTrue(pd.isna(sku.loc["20003", "weekly_cv"]))
        before = pd.DataFrame([(days[0] - pd.Timedelta(days=1), "20003", 200, 1000.)],
                              columns=self.sales.columns)
        pd.testing.assert_frame_equal(self.prepare(pd.concat([before, self.sales]))[3], sku)
        for start in [val, test]:
            changed = self.sales.copy()
            changed.loc[changed.date >= days[start], ["qty", "revenue"]] = [700, 1.]
            extra = pd.DataFrame([(days[start], "20003", 8000, 1.)], columns=changed.columns)
            _, _, _, again, altered, _ = self.prepare(pd.concat([changed, extra]))
            pd.testing.assert_frame_equal(again, sku)
            np.testing.assert_array_equal(y[:start], altered[:start])
            if start == test:
                a, scores = validate(y, val, test, sku, True)
                b, updated = validate(altered, val, test, again, True)
                np.testing.assert_array_equal(a, b)
                pd.testing.assert_frame_equal(scores, updated)

    def test_empty_cohort_and_invalid_roster(self):
        with self.assertRaisesRegex(ValueError, "没有收入"):
            self.prepare(self.sales[self.sales.sku == "99999"])
        for bad in [self.frozen.iloc[:2], self.frozen.assign(reference_price=[4., 5., np.nan]),
                    self.frozen.assign(sku=["20001", "20002", "20002"])]:
            with self.assertRaises(ValueError):
                prepare_frozen_cohort(self.sales, self.cfg, bad)

    def test_replay_reconciles_with_inventory(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            cleaning = pd.DataFrame([{"kept_rows": len(self.sales)}])
            compute_from_sales(out, self.cfg, "demo", None, [.75], ["S1", "S4"], 2,
                               "scipy", 1, self.sales, cleaning, frozen=self.frozen)
            runs = pd.read_csv(out / "runs.csv")
            self.assertEqual(len(runs), 12)
            self.assertTrue(pd.read_csv(out / "audit.csv").errors.eq(0).all())
            inventory = pd.read_csv(out / "inventory.csv", dtype={"sku": str})
            self.assertEqual(len(inventory), 122 * 3 * 3 * 2)
            first = runs[runs.seed.eq(self.cfg["seed"])].set_index(["scenario", "policy"])
            for key, code in zip(("qualified", "low_activity", "zero"), self.frozen.sku):
                traced = inventory[inventory.sku.eq(code)].groupby(["scenario", "policy"])
                for metric in ("demand", "lost"):
                    pd.testing.assert_series_equal(first[f"{metric}_{key}"], traced[metric].sum(),
                                                   check_names=False)

    def test_revival_only_after_observation(self):
        days, val, test, sku, y, _ = self.prepare(self.sales)
        winners, _ = validate(y, val, test, sku, True)
        data = days, test, y, market(sku, self.cfg), winners
        for policy in ("P1", "P2", "P3"):
            _, log = simulate(policy, "S1", 1., self.cfg["seed"], data, self.cfg, "scipy", True)
            history = [r for r in log["inventory"] if r["sku"] == "20003"]
            self.assertEqual(history[0]["opening"], 0)
            self.assertEqual(history[7]["lost"], 5)
            orders = [r for r in log["orders"] if r["sku"] == "20003"]
            self.assertEqual(bool(orders), policy != "P1")
            self.assertTrue(all(pd.Timestamp(r["date"]) > self.revival for r in orders))


class FrozenResults(TestCase):
    folder = ROOT / "examples/frozen_cohort"

    def test_roster_and_audit(self):
        ref = pd.read_csv(EARLY / "products.csv", dtype={"sku": str}).set_index("sku")
        sku = pd.read_csv(self.folder / "cohort.csv", dtype={"sku": str}).set_index("sku")
        self.assertEqual(len(sku), 30)
        self.assertEqual(set(ref.index), set(sku.index))
        self.assertEqual(sku.training_status.value_counts().to_dict(),
                         {"qualified": 18, "low_activity": 6, "zero": 6})
        zero = sku.active.eq(0)
        self.assertTrue(sku.training_status.eq("zero").equals(zero))
        self.assertTrue(sku.training_status.eq("qualified").equals(sku.active.ge(12)))
        self.assertTrue(sku.price_source.eq("early_train_carry").equals(zero))
        self.assertTrue(sku.loc[~zero, "price_source"].eq("late_train").all())
        self.assertTrue(sku.loc[zero, "xyz"].eq("U").all())
        self.assertTrue(sku.loc[zero, "abc"].eq("C").all())
        np.testing.assert_array_equal(sku.reference_price[zero], ref.loc[sku.index[zero], "reference_price"])
        active = sku.loc[~zero]
        np.testing.assert_allclose(active.reference_price, active.train_revenue / active.units,
                                   rtol=0, atol=.000051)
        audit = pd.read_csv(self.folder / "audit.csv")
        self.assertEqual(set(audit.item), {"stock_flow", "weekly_limits", "invoice_total",
                                           "paired_demand", "candidate_count", "cost_identity"})
        self.assertEqual(len(audit), 6)
        self.assertTrue(audit.errors.eq(0).all())

    def test_all_seeds_groups_and_intervals(self):
        late = pd.read_csv(self.folder / "runs.csv")
        early = pd.read_csv(EARLY / "runs.csv")
        cohort = pd.read_csv(self.folder / "cohort.csv")
        info = json.loads((self.folder / "run.json").read_text(encoding="utf-8"))
        cfg = json.loads((PUBLISHED / "run.json").read_text(encoding="utf-8"))["config"]
        self.assertEqual(info["config"], cfg)
        self.assertEqual((len(early), len(late)), (180, 180))
        seeds = range(cfg["seed"], cfg["seed"] + 30)
        paired = compare_windows(early, late, seeds, contrasts=CONTRASTS).rename(
            columns=lambda s: s.replace("prior", "early").replace("published", "late"))
        self.assertEqual(set(paired.comparison), {"P1", "P2", "P3", "P3-P1", "P3-P2"})
        status = status_summary(late, cohort)
        self.assertEqual(len(status), 18)
        self.assertTrue(status.loc[status.demand.eq(0), "fill"].isna().all())
        for name, frame in (("comparison", paired), ("status", status)):
            pd.testing.assert_frame_equal(pd.read_csv(self.folder / f"{name}.csv"), frame,
                                          atol=1e-8, rtol=0)
        late.loc[0, "lost_zero"] += 1
        with self.assertRaisesRegex(ValueError, "缺货"):
            status_summary(late, cohort)
