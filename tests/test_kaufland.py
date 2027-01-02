"""用小型人工日历验证零售规则，用发布归档核对独立实验。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from scipy.optimize import milp

from dashboard import app
from src.archive import read_json
from src.kaufland import (FILES, PANELS, ROOT, calibrated, cohort, config, holdout,
                           read_inputs, validate)
from src.kaufland_report import comparisons, unit_ceiling, verify, verify_inputs
from src.planning import candidates, evaluate, greedy, optimize, solve
from src.simulation import simulate


def sample():
    cfg = dict(config(), n_sku=2)
    dates = pd.date_range(cfg["start"], cfg["end"])
    items = pd.DataFrame(dict(sku=["q", "p", "kg", "short"], unit=[" ST", "ST ", "KG", "ST"],
                              mhd=[122, 123, 400, 121], order_qty=[7, 12, 3, 2],
                              min_stock=2, max_stock=10, storage_cost=.02, transport_qty=150,
                              item_prio=[.25, .249, .32, .1]))
    records = pd.DataFrame([(code, d, qty) for d in dates for code, qty in (("q", 1), ("p", 10))],
                           columns=["sku", "the_date", "sold_qty"])
    return cfg, items, records


class RetailInputs(TestCase):
    def test_version_and_no_overwrite(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / ("k_" + next(iter(FILES)))
            path.write_bytes(b"old file")
            with patch("src.kaufland.urlopen") as download, self.assertRaisesRegex(ValueError, "版本"):
                read_inputs(path.parent, True)
            download.assert_not_called()
            self.assertEqual(path.read_bytes(), b"old file")

    def test_selection_and_forecast_do_not_see_test_period(self):
        cfg, items, sales = sample()
        _, val, test, sku, y, _, x, info = cohort(items, sales, cfg)
        self.assertEqual((info["pieces"], info["selected"]), (3, 2))
        self.assertEqual(list(x.index), ["p", "q"])
        self.assertEqual(list(sku.abc), ["A", "B"])
        winners, _ = validate(y, val, test, sku, extended=True)
        sales.loc[(sales.the_date >= cfg["test"]) & (sales.sku == "q"), "sold_qty"] = 500
        sales.loc[(sales.the_date == cfg["end"]) & (sales.sku == "q"), "sold_qty"] = -1
        _, _, _, changed, y2, _, _, info = cohort(items, sales, cfg)
        pd.testing.assert_frame_equal(sku, changed)
        np.testing.assert_array_equal(winners, validate(y2, val, test, changed, extended=True)[0])
        self.assertEqual((info["negative_days"], y2[-1, 1]), (1, 0))
        result = holdout(y2, test, winners)
        self.assertTrue(result[result.week == 1].error.eq(-499 * 7).all())
        self.assertTrue(result[result.week == 18].days.eq(3).all())

    def test_incomplete_grid_bad_master_and_fractional_pieces(self):
        cfg, items, sales = sample()
        for invalid in (sales.iloc[:-1], pd.concat([sales, sales.iloc[:1]]), sales.assign(sold_qty=2.5)):
            with self.assertRaisesRegex(ValueError, "日销量"):
                cohort(items, invalid, cfg)
        for invalid in (items.assign(order_qty=0), items.assign(transport_qty=1.2),
                        items.assign(storage_cost=-.01), items.assign(min_stock=11)):
            with self.assertRaisesRegex(ValueError, "主数据"):
                cohort(invalid, sales, cfg)


class RetailOrders(TestCase):
    def setUp(self):
        self.cfg, items, sales = sample()
        self.days, val, self.test, sku, self.y, _, x, _ = cohort(items, sales, self.cfg)
        self.m = calibrated(sku, x.iloc[::-1], self.cfg, PANELS["pack"])
        self.unit = calibrated(sku, x, self.cfg, PANELS["unit"])
        self.winners, _ = validate(self.y, val, self.test, sku, extended=True)
        self.incoming = np.zeros((28, 2), dtype=int)

    def test_greedy_rounds_each_supplier_without_overspending(self):
        m = self.m
        for policy in ("P1", "P2"):
            def order(market, money):
                return greedy(policy, market, np.array([191, 21]), m.mu, money,
                              np.array([13, 13, 11]), m.lead)[0]
            np.testing.assert_array_equal(order(m, 1512), [12, 12, 0])
            np.testing.assert_array_equal(order(m, 1511), [12, 0, 0])
            np.testing.assert_array_equal(order(m, 719), [0, 0, 0])
            np.testing.assert_array_equal(order(self.unit, 1512), [13, 6, 0])

    def test_split_does_not_inflate_small_gap_or_pool_capacity_tails(self):
        m = self.m
        stock = np.array([205, 21])
        for cap in (11, 39):
            options = candidates(m, stock, self.incoming, m.mu, np.full(3, cap), m.lead, True)
            self.assertFalse((options % m.retail.pack[:, None, None]).any())
            self.assertEqual(options.sum(axis=2).max(), 12 if cap == 39 else 0)
        for budget in (0, 719, 12000):
            chosen, _ = optimize(m, np.zeros(2, int), self.incoming, m.mu, self.y[:self.test],
                                 budget, np.array([12, 11, 9]), m.lead, 11, self.cfg, "scipy")
            self.assertLessEqual((chosen * m.unit).sum(), budget)
            self.assertTrue((chosen.sum(axis=0) <= [12, 11, 9]).all())
            self.assertFalse((chosen % m.retail.pack[:, None]).any())

    def test_overnight_charge_matches_forward_scoring(self):
        m = self.m
        m.prob[:] = 1
        np.testing.assert_allclose(m.overnight(np.array([9, 13])), [0, 6])
        options = np.zeros((2, 2, 3), int)
        options[0, 1, 0] = 12
        cost = evaluate(options, m, np.zeros(2), self.incoming, np.zeros((56, 2)), np.zeros(2),
                        m.lead, np.random.default_rng(10), 3)
        self.assertAlmostEqual(cost[0, 1], (28 - 14) * (12 - 10) * 2)
        np.testing.assert_allclose(cost[:, 0], 0)

    def test_priority_threshold_and_abc_are_distinct(self):
        m = self.m
        options = np.zeros((2, 1, 3), int)
        for case, expected in ((True, [0, 25.2]), (False, [25.2, 0])):
            _, slack = evaluate(options, m, np.zeros(2), self.incoming, np.ones((56, 2)), np.ones(2),
                                m.lead, np.random.default_rng(10), 3, priority=True, case_priority=case)
            np.testing.assert_allclose(slack[:, 0], expected)
        with self.assertRaisesRegex(ValueError, "同时"):
            optimize(m, np.zeros(2), self.incoming, m.mu, self.y[:self.test], 1, m.capacity, m.lead,
                     1, dict(self.cfg, a_priority=True, case_priority=True), "scipy")

    def test_false_infeasibility_rechecks_identical_constraints(self):
        # 构造第二阶段误报。即使保供方案成本更高，也不能换回空单或放松服务上限。
        seen = []
        def solver(c, **kw):
            seen.append(kw)
            if len(seen) == 2:
                return SimpleNamespace(success=False, status=2, message="infeasible")
            return milp(c, **kw)
        plans = np.array([[[0, 0, 0], [12, 0, 0]]])
        args = (plans, np.array([[0., 20.]]), self.m.unit[:1], 720, np.array([12, 0, 0]))
        with patch("src.planning.milp", side_effect=solver), self.assertWarnsRegex(RuntimeWarning, "预求解"):
            pick, _ = solve(*args, priority=np.array([[20., .251]]))
        self.assertEqual(pick.item(), 1)
        self.assertEqual(len(seen), 3)
        self.assertFalse(seen[-1]["options"]["presolve"])
        for a, b in zip(seen[-2]["constraints"], seen[-1]["constraints"]):
            for name in ("A", "lb", "ub"):
                np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
        failed = SimpleNamespace(success=False, status=2, message="infeasible")
        with patch("src.planning.milp", return_value=failed) as job, self.assertRaises(RuntimeError):
            solve(*args)
        self.assertEqual(job.call_count, 1)

    def test_replay_matches_daily_stock_and_rejects_nonmultiple(self):
        data = self.days, self.test, self.y, self.m, self.winners
        cfg = dict(self.cfg, eta_visibility="promised", demand_visibility="stockout_adjusted")
        stats, log = simulate("P2", "S4", .75, 12, data, cfg, "scipy", True)
        inv = pd.DataFrame(log["inventory"])
        self.assertAlmostEqual(stats["holding"], (inv.closing - 10).clip(lower=0).sum() * .02)
        self.assertAlmostEqual(stats["priority_empty"], inv[inv.sku == "q"].closing.eq(0).mean())
        self.assertEqual(stats["case_filled"], inv[inv.sku == "q"].filled.sum())
        self.assertEqual(stats["order_lines"], len(log["orders"]))
        self.assertEqual(stats["nonmultiple_lines"], 0)
        with patch("src.simulation.greedy", return_value=np.ones((2, 3), int)), self.assertRaisesRegex(
                RuntimeError, "订货倍数"):
            simulate("P1", "S0", .75, 12, data, cfg, "scipy")


class RetailArchive(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = ROOT / "examples/kaufland"
        cls.meta = read_json(cls.path / "study.json")
        cls.runs = pd.read_csv(cls.path / "runs.csv")
        cls.audit = pd.read_csv(cls.path / "audit.csv")

    def test_reject_missing_pairs_invalid_order_and_misreported_service(self):
        seeds = self.meta["seeds"]
        with self.assertRaises(ValueError):
            verify(self.runs.iloc[1:], self.audit, seeds)
        for col, value in (("nonmultiple_lines", 1), ("case_filled", -1), ("fill_case", 1.5)):
            bad = self.runs.copy()
            bad.loc[bad.panel == "pack", col] = value
            with self.assertRaises(ValueError):
                verify(bad, self.audit, seeds)
        with self.assertRaises(ValueError):
            verify(self.runs, self.audit.iloc[1:], seeds)

    def test_reject_missing_week_and_bad_calibration(self):
        cal = pd.read_csv(self.path / "calibration.csv")
        weeks = pd.read_csv(self.path / "holdout.csv")
        with self.assertRaises(ValueError):
            verify_inputs(self.meta, cal, weeks.iloc[:-1])
        with self.assertRaises(ValueError):
            verify_inputs(self.meta, cal.assign(count=30), weeks)

    def test_budget_ceiling_and_end_balance(self):
        self.assertEqual(unit_ceiling(config(), .75, "S4"), 12196 + 16 * 3548 + 2 * 2838)
        self.assertEqual(unit_ceiling(config(), .75, "S1"), 12196 + 18 * 3548)
        bad = self.runs.copy()
        bad.loc[bad.index[-1], "end_inbound"] += 1
        with self.assertRaisesRegex(ValueError, "不平衡"):
            verify(bad, self.audit, self.meta["seeds"])

    def test_seed_pairing_and_dashboard(self):
        sub = self.runs[self.runs.panel.isin(["pack", "unit"]) & self.runs.scenario.eq("S4")].copy()
        sub["fill_other"] = (sub.filled - sub.case_filled) / (sub.demand - sub.case_demand)
        pairs = comparisons(sub.sample(frac=1, random_state=19), self.meta["seeds"])
        key = pairs[(pairs.panel == "pack") & (pairs.baseline == "unit") &
                    (pairs.arm == "adjust_3") & (pairs.metric == "fill")]
        rows = [app.retail_table(self.path / "summary.csv", p, "S4") for p in ("pack", "unit")]
        self.assertAlmostEqual(key.delta.item(), 100 * (rows[0].at["adjust_3", "fill"]
                                                       - rows[1].at["adjust_3", "fill"]), places=5)
        self.assertTrue(rows[0].nonmultiple.eq(0).all())
        self.assertTrue(rows[1].nonmultiple.gt(0).all())
        ui = Mock()
        ui.selectbox.return_value = "pack"
        ui.radio.return_value = "S4"
        app.show_retail(ui, self.path / "summary.csv")
        self.assertIn("重点满足率", ui.table.call_args.args[0])
        self.assertIn("71.00%", str(ui.caption.call_args_list))
