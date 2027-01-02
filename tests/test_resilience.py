"""缺货反馈的信息边界、持续恢复、A 类优先和历史配对。"""
import io
import itertools
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import run
from dashboard import app
from src import simulation
from src.archive import read_json
from src.data import load_sales, prepare
from src.experiment import ROOT, compute
from src.forecast import adjust_stockouts, validate
from src.metrics import resilience, sustained_day
from src.planning import market, solve
from src.publish import publish
from src.resilience_report import comparisons, verify, reconcile, summary
from src.resilience_study import rosters


class StockoutCorrection(TestCase):
    def test_ceiling_and_zero_stock(self):
        prior = np.full((56, 2), 4)
        sold = np.array([[0, 8], [0, 1], [2, 0]])
        ends = np.array([[2, 0], [0, 1], [0, 0]])
        original = sold.copy()
        adjusted = adjust_stockouts(prior, sold, ends)
        np.testing.assert_allclose(adjusted, [[0, 8], [55*4/56, 1], [54*4/55, (54*4+9)/56]])
        np.testing.assert_array_equal(sold, original)
        zeros = np.zeros((70, 2))
        np.testing.assert_array_equal(adjust_stockouts(prior, zeros, zeros), 4)
        np.testing.assert_array_equal(adjust_stockouts(prior, sold, ends + 1), sold)

    def test_invisible_requests_cannot_change_orders(self):
        cfg = dict(read_json(ROOT / "config/base.json"), n_sku=3, starting_days=0,
                   demand_visibility="stockout_adjusted", eta_visibility="promised", a_priority=True)
        sales, _ = load_sales("demo", None, cfg)
        days, val, test, sku, y, _ = prepare(sales, cfg)
        winner, _ = validate(y, val, test, sku)
        for policy in ("P2", "P3"):
            logs = []
            for demand in (1000, 10000):
                altered = y.copy()
                altered[test, 0] = demand
                data = days, test, altered, market(sku, cfg), winner
                with patch.object(simulation, "predict", wraps=simulation.predict) as predict, \
                        patch.object(simulation, "optimize", wraps=simulation.optimize) as opt:
                    stats, log = simulation.simulate(policy, "S4", .75, 123, data, cfg, "scipy", True)
                logs.append((stats, log))
                for week, call in enumerate(predict.call_args_list):
                    self.assertEqual(len(call.args[0]), test + week*7)
                    if policy == "P3":
                        np.testing.assert_array_equal(call.args[0], opt.call_args_list[week].args[4])
            a, b = logs
            self.assertEqual(b[0]["demand"] - a[0]["demand"], 9000)
            self.assertEqual(a[1]["orders"], b[1]["orders"])
            self.assertEqual(a[1]["candidates"], b[1]["candidates"])

    def test_config_and_export(self):
        cfg = dict(read_json(ROOT / "config/base.json"), n_sku=3,
                   demand_visibility="stockout_adjusted", a_priority=True)
        run.validate_config(cfg, 1)
        with self.assertRaisesRegex(ValueError, "a_priority"):
            run.validate_config(dict(cfg, a_priority=1), 1)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            compute(out, cfg, "demo", None, [.75], ["S1"], 1, "scipy", 1)
            publish(out)
            self.assertIn("持续恢复", (out / "report.md").read_text(encoding="utf-8"))
            self.assertIn('"a_priority":true', (out / "dashboard.html").read_text(encoding="utf-8"))
            self.assertIn("stable_28", pd.read_csv(out / "summary.csv"))


class Service(TestCase):
    def test_two_full_weeks(self):
        need = np.ones(30, dtype=int)
        self.assertEqual(sustained_day(need, need, .95), 14)
        missed = need.copy()
        missed[7] = 0
        self.assertEqual(sustained_day(need, missed, .95), 22)
        self.assertTrue(np.isnan(sustained_day(need[:13], need[:13], .95)))
        self.assertTrue(np.isnan(sustained_day(need*0, need*0, .95)))
        self.assertTrue(np.isnan(sustained_day(need, np.r_[need[:7], need[7:]*0], .95)))

    def test_event_boundaries_and_follow_up(self):
        cfg = dict(event_offset=2, event_days=5, recovery_target=.95)
        req = np.ones((35, 2), dtype=int)
        filled = req.copy()
        filled[2:7] = 0
        filled[7:, 1] = 0
        def sample(scenario, n):
            return resilience(req[:n], filled[:n], np.array([True, False]), cfg, scenario)
        row = sample("S4", 35)
        self.assertEqual(row["event_fill"], 0)
        self.assertEqual(row["lost_through_28"], 38)
        self.assertEqual(row["stable_a_day"], 14)
        self.assertEqual(row["stable_28"], 0)
        self.assertTrue(np.isnan(sample("S4", 34)["stable_28"]))
        self.assertTrue(np.isnan(sample("S0", 35)["stable_14"]))

    def test_priority_matches_exhaustive_lexicographic_solution(self):
        plans = np.array([[[0,0,0], [1,0,0], [0,1,0]], [[0,0,0], [1,0,0], [0,1,0]]])
        cost = np.array([[0, 7, 1], [0, -90, -10]])
        slack = np.array([[5.75, .75, .75], [0., 0., 0.]])
        units = np.array([[2, 3, 4], [2, 4, 5]])
        caps = np.ones(3, dtype=int)
        for budget in (0, 1, 2, 3, 4, 5, 10):
            chosen, spend = solve(plans, cost, units, budget, caps, priority=slack)
            def score(i, j):
                return slack[0, i]+slack[1, j], cost[0, i]+cost[1, j]
            valid = [score(i, j) for i, j in itertools.product(range(3), repeat=2)
                     if spend[0, i]+spend[1, j] <= budget and np.all(plans[0,i]+plans[1,j] <= caps)]
            self.assertEqual(score(*chosen), min(valid))


class Study(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = ROOT / "examples/resilience"
        cls.meta = read_json(cls.folder / "study.json")
        cls.frames = {k: pd.read_csv(cls.folder / f"{k}.csv", dtype={"sku": str})
                      for k in ("runs", "audit", "rosters")}

    def test_new_groups_ignore_later_transactions(self):
        cfg = dict(start="2009-01-01", validation="2010-01-01", n_sku=2, min_active_days=1)
        data = pd.DataFrame(dict(sku=list("abcdefgh"), qty=1, revenue=np.arange(1,9),
                                 date=pd.Timestamp("2009-07-01")))
        def groups(frame):
            return rosters(frame, {"frozen_cohort": {"early_config": cfg}},
                           pd.DataFrame(dict(sku=["a","b"])))
        before = groups(data)
        after = groups(pd.concat([data, data.assign(date=pd.Timestamp("2011-01-01"), revenue=1000)]))
        self.assertEqual(pd.concat(before.values()).sku.nunique(), 6)
        for name in before:
            pd.testing.assert_frame_equal(before[name], after[name])

    def test_archive_tampering(self):
        verify(self.frames, self.meta, self.folder.parent)
        for key, column, value in (("runs", "stable_14", 2), ("audit", "errors", 1),
                                   ("rosters", "sku", "bad"), ("runs", "policy", "P0")):
            damaged = self.frames[key].copy()
            damaged.loc[0, column] = value
            with self.assertRaises(ValueError):
                verify({**self.frames, key: damaged}, self.meta, self.folder.parent)
        with self.assertRaises(ValueError):
            verify(self.frames, dict(self.meta, seeds=[1,2]), self.folder.parent)
        changed = self.frames["runs"].copy()
        changed.loc[changed.arm == "sold_2", "spend"] += 1
        with self.assertRaises(ValueError):
            reconcile(changed, self.meta["seeds"], self.folder.parent)

    def test_effects_and_controls(self):
        runs = self.frames["runs"]
        self.assertEqual(len(runs), 3960)
        subset = runs[runs.panel == "frozen"]
        costs = subset[subset.scenario == "S4"].pivot(index="seed", columns="arm", values="total_cost")
        effects = comparisons(subset.sample(frac=1, random_state=15), self.meta["seeds"])
        row = effects.query("scenario=='S4' and arm=='adjust_3' and reference=='sold_3' and metric=='total_cost'")
        self.assertAlmostEqual(row.delta.item(), (costs.adjust_3 - costs.sold_3).mean())
        results = summary(subset).set_index(["scenario", "arm"])
        ref = results.loc[("S4", "adjust_3"), :]
        self.assertAlmostEqual(ref.extra_lost, ref.lost_through_28 - results.loc[("S0", "adjust_3"), "lost_through_28"])
        self.assertEqual((ref.recovered, ref.stable), (23, 0))
        self.assertFalse(results.loc[("S4","sold_2"),"frontier"])
        self.assertTrue(results.loc[("S4","adjust_2"),"frontier"])

    def test_dashboard(self):
        rows = app.resilience_table(self.folder / "summary.csv", "frozen", "S4")
        self.assertEqual(len(rows), 6)
        with patch.object(app.subprocess, "run", return_value=Mock(returncode=0)) as launch:
            _, error = app.run_experiment("demo", 3, 75, "S4", 1, 90, 0, False,
                                          a_priority=True, demand_visibility="stockout_adjusted")
            self.assertIsNone(error)
            self.assertIn("--a-priority", launch.call_args.args[0])
            self.assertIn("stockout_adjusted", launch.call_args.args[0])
        batch = ROOT / "examples/uci"
        meta = read_json(batch / "run.json")
        meta["config"].update(a_priority=True, demand_visibility="stockout_adjusted")
        ui = Mock()
        ui.selectbox.return_value = meta["event_start"]
        app.show_plan(ui, batch, meta, *(app.read_slice(batch, name, "S1", .75, "P3")
                                       for name in ("weeks", "orders")))
        export = pd.read_csv(io.BytesIO(ui.download_button.call_args.args[1]))
        self.assertTrue(export.a_priority.all())
        self.assertTrue(export.demand_visibility.eq("stockout_adjusted").all())
