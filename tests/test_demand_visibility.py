"""观测截断只能改变采购信息，不能改变真实请求或向决策泄漏缺货。"""
import io
import json
import sys
from contextlib import redirect_stderr
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

import run
from src import simulation
from src.archive import check_visibility
from src.data import load_sales, prepare
from src.demand_visibility import LATE, ROOT, paired
from src.forecast import validate
from src.planning import market


class Visibility(TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = json.loads((ROOT / "config/base.json").read_text(encoding="utf-8"))
        cls.cfg = dict(cfg, n_sku=3, starting_days=2)
        sales, _ = load_sales("demo", None, cls.cfg)
        days, val, test, sku, y, _ = prepare(sales, cls.cfg)
        winners, _ = validate(y, val, test, sku, extended=True)
        cls.data = days, test, y, market(sku, cls.cfg), winners

    def replay(self, policy, mode=None, data=None):
        cfg = self.cfg if mode is None else dict(self.cfg, demand_visibility=mode)
        return simulation.simulate(policy, "S1", .75, cfg["seed"], data or self.data,
                                   cfg, "scipy", True)

    def test_invalid_config_and_cli(self):
        for bad in ("fulfilled", None, True, 0):
            with self.assertRaisesRegex(ValueError, "demand_visibility"):
                run.validate_config(dict(self.cfg, demand_visibility=bad), 1)
        with self.assertRaisesRegex(ValueError, "demand_visibility"):
            self.replay("P3", "other")
        with patch.object(sys, "argv", ["run.py", "--demand-visibility", "other"]), \
                redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            run.main()
        self.assertEqual(error.exception.code, 2)

    def test_default_and_fixed_policy(self):
        for policy in ("P1", "P2", "P3"):
            original, log = self.replay(policy)
            explicit, full = self.replay(policy, "requests")
            pd.testing.assert_series_equal(pd.Series(original), pd.Series(explicit), check_exact=True)
            self.assertEqual(log, full)
        initial, full = self.replay("P1")
        pos, censored = self.replay("P1", "fulfilled_only")
        pd.testing.assert_series_equal(pd.Series(initial), pd.Series(pos), check_exact=True)
        self.assertEqual(full, censored)

    def test_unobserved_lost_units_do_not_enter_forecast_or_planning(self):
        days, test, y, m, winners = self.data
        for policy in ("P2", "P3"):
            paths = []
            for request in (10000, 20000):
                altered = y.copy()
                # 首日的额外请求全部丢失，首周以后仍有常规销售。
                altered[test, 0] = request
                with patch.object(simulation, "predict", wraps=simulation.predict) as predict, \
                        patch.object(simulation, "optimize", wraps=simulation.optimize) as optimize:
                    result, log = self.replay(policy, "fulfilled_only",
                                              (days, test, altered, m, winners))
                sold = np.array([r["filled"] for r in log["inventory"]]).reshape(-1, len(m.names))
                self.assertLess(sold[0, 0], request)
                self.assertEqual(predict.call_count, len(log["weeks"]))
                if policy == "P3":
                    self.assertEqual(optimize.call_count, predict.call_count)
                for week, call in enumerate(predict.call_args_list):
                    expected = np.concatenate((y[:test], sold[:7 * week]))
                    np.testing.assert_array_equal(call.args[0], expected)
                    np.testing.assert_array_equal(call.args[1], winners)
                    if policy == "P3":
                        np.testing.assert_array_equal(optimize.call_args_list[week].args[4], expected)
                paths.append((result, sold, log))
            a, b = paths
            np.testing.assert_array_equal(a[1], b[1])
            self.assertEqual(a[2]["orders"], b[2]["orders"])
            self.assertEqual(a[2]["candidates"], b[2]["candidates"])
            self.assertEqual(b[0]["demand"] - a[0]["demand"], 10000)
            self.assertGreater(b[0]["lost_margin"], a[0]["lost_margin"])


class PublishedVisibility(TestCase):
    def test_pairs_and_corruption(self):
        folder = ROOT / "examples/demand_visibility"
        runs = pd.read_csv(folder / "runs.csv")
        ref = pd.read_csv(LATE / "runs.csv")
        meta = json.loads((folder / "study.json").read_text(encoding="utf-8"))
        seeds = meta["seeds"]
        self.assertEqual((len(runs), len(seeds)), (120, 30))
        self.assertEqual(set(runs.policy), {"P2", "P3"})
        self.assertEqual(meta["config"]["demand_visibility"], "fulfilled_only")
        summary = paired(runs, ref, seeds)
        pd.testing.assert_frame_equal(summary, pd.read_csv(folder / "comparison.csv"),
                                      rtol=0, atol=1e-7)
        for bad in (runs.iloc[:-1], runs.assign(demand=runs.demand + 1),
                    runs.assign(seed=seeds[0]), runs.assign(demand_visibility="requests")):
            with self.assertRaises(ValueError):
                paired(bad, ref, seeds)
        # 单独按种子对齐，验证单位、方向和每个策略自己的原始基准。
        for r in summary.itertuples():
            mask = (runs.policy == r.policy) & (runs.scenario == r.scenario)
            before = ref[(ref.scenario == r.scenario) & (ref.policy == r.policy)].set_index("seed")
            delta = runs.loc[mask].set_index("seed")[r.metric] - before[r.metric]
            self.assertAlmostEqual(delta.mean() * (100 if r.metric in ("fill", "fill_a") else 1),
                                   r.delta, places=6)

    def test_archive_reference_metadata(self):
        folder = ROOT / "examples/demand_visibility"
        runs = pd.read_csv(folder / "runs.csv")
        audit = pd.read_csv(folder / "audit.csv")
        meta = json.loads((folder / "study.json").read_text(encoding="utf-8"))
        check_visibility(folder, runs, meta, audit)
        with self.assertRaisesRegex(ValueError, "原批次参数"):
            check_visibility(folder, runs, dict(meta, reference="examples/uci"), audit)
