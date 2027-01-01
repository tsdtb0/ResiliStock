"""不需要 Streamlit 或网络，直接核对已发布批次和实验入口。"""
import io
import json
import subprocess
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from dashboard import app


class Dashboard(unittest.TestCase):
    def setUp(self):
        self.folder = app.root / "examples" / "uci"
        self.meta = json.loads((self.folder / "run.json").read_text(encoding="utf-8"))
        self.weeks = app.read_slice(self.folder, "weeks", "S1", .75, "P3")
        self.orders = app.read_slice(self.folder, "orders", "S1", .75, "P3")
        self.week = self.weeks.loc[self.weeks.date == "2011-08-29"].iloc[0]
        self.ui = Mock()
        self.ui.selectbox.return_value = self.week.date

    def test_published_plan_and_download(self):
        self.assertEqual((self.week.budget, self.week.spent, self.week.free), (2365.70, 2337.81, 27.89))
        app.show_plan(self.ui, self.folder, self.meta, self.weeks, self.orders)
        self.assertEqual(self.ui.table.call_args.args[0].values.tolist(),
                         [["A", 0, 0, 0], ["B", 588, 518, 70], ["C", 268, 0, 268]])
        rows = self.ui.dataframe.call_args.args[0]
        self.assertEqual(len(rows), 6)
        item = rows.loc[rows.SKU == "22423"].iloc[0]
        self.assertEqual((item.ABC, item.XYZ, item["日预测（件）"], item["在手"], item["在途"]),
                         ("A", "Y", 32.27, 393, 152))
        _, data, name, _ = self.ui.download_button.call_args.args
        export = pd.read_csv(io.BytesIO(data), dtype={"sku": str})
        self.assertIn("uci_S1_75%_P3_2011-08-29_20261229", name)
        self.assertEqual(export.units.sum(), 518)
        self.assertAlmostEqual(export.spend.sum(), 2337.81)
        for field, value in dict(source="uci", eta_visibility="confirmed", demand_visibility="requests", scenario="S1", budget_ratio=.75, budget=2365.70,
                                 policy="P3", seed=20261229, date="2011-08-29").items():
            self.assertTrue(export[field].eq(value).all(), field)
        self.assertAlmostEqual(export.loc[export.sku == "22423", "forecast"].item(), 32.267997)

    def test_service_settings_and_plan(self):
        cfg = dict(service_target=.85, service_penalty=.5, a_service_penalty=2.)
        self.assertIn("A 类合计 £2.50/件", app.service_summary(cfg))
        self.assertIn("关闭", app.service_summary({}))
        self.assertIn("目标为 0", app.service_summary(dict(cfg, service_target=0)))
        app.show_plan(self.ui, self.folder, dict(self.meta, config=cfg), self.weeks, self.orders)
        data = self.ui.download_button.call_args.args[1]
        rows = pd.read_csv(io.BytesIO(data))
        for field, value in cfg.items():
            self.assertTrue(rows[field].eq(value).all())

    @patch("dashboard.app.subprocess.run")
    def test_demand_mode_submission_and_export(self, launch):
        launch.return_value = subprocess.CompletedProcess([], 0)
        app.run_experiment("demo", 3, 75, "S1", 1, 90, 0., False)
        self.assertNotIn("--demand-visibility", launch.call_args.args[0])
        _, error = app.run_experiment("demo", 3, 75, "S1", 1, 90, 0., False,
                                      demand_visibility="fulfilled_only")
        self.assertIsNone(error)
        args = launch.call_args.args[0]
        self.assertEqual(args[args.index("--demand-visibility") + 1], "fulfilled_only")
        launch.reset_mock()
        _, error = app.run_experiment("demo", 3, 75, "S1", 1, 90, 0., False,
                                      demand_visibility="invalid")
        self.assertIn("需求观测", error)
        launch.assert_not_called()
        app.show_plan(self.ui, self.folder,
                      dict(self.meta, config={"demand_visibility": "fulfilled_only"}),
                      self.weeks, self.orders)
        rows = pd.read_csv(io.BytesIO(self.ui.download_button.call_args.args[1]))
        self.assertTrue(rows.demand_visibility.eq("fulfilled_only").all())

    def test_published_protection_comparison(self):
        for window in ("early", "late"):
            for scene in ("S1", "S4"):
                frame = app.protection_table(app.root / "examples", window, scene)
                self.assertEqual(frame.shape, (5, 3))
        frame = app.protection_table(app.root / "examples", "late", "S1")
        self.assertEqual(frame.loc["P2 动态补货"].tolist(), ["£7,951.13", "63.15%", "93.12%"])
        self.assertEqual(frame.loc["P3 协同优化"].tolist(), ["£8,528.22", "67.65%", "73.92%"])
        self.assertEqual(frame.loc["P3 + £2.00/件"].tolist(),
                         ["£8,617.21 (+88.98)", "67.99% (+0.34)", "82.61% (+8.69)"])

    def test_missing_or_mismatched_archives(self):
        folder = app.root / "examples"
        base = pd.read_csv(folder / "frozen_cohort/comparison.csv")
        prices = pd.read_csv(folder / "a_service/comparison.csv")
        for inputs in ([FileNotFoundError()], [base, FileNotFoundError()], [base, pd.DataFrame()],
                       [base, prices.assign(original=0)], [base, prices.assign(n_pairs=1)],
                       [base, prices.assign(delta=float("nan"))]):
            ui = Mock()
            left, right = Mock(), Mock()
            left.radio.return_value, right.radio.return_value = "late", "S1"
            ui.columns.return_value = (left, right)
            with patch.object(pd, "read_csv", side_effect=inputs):
                app.show_protection(ui)
            ui.table.assert_not_called()
            self.assertIn("历史对照暂不可用", ui.info.call_args.args[0])

    @patch("dashboard.app.subprocess.run")
    def test_invalid_service_parameters(self, launch):
        for target, base, extra in [(101, 0., 0.), (90, -.1, 0.), (90, 0., -1.), (90, 0., None),
                                    (90, 0., float("inf")), (90, 0., float("nan"))]:
            batch, error = app.run_experiment("demo", 3, 75, "S1", 1, target, base, False,
                                              a_penalty=extra)
            self.assertIsNone(batch)
            self.assertIn("影子价格", error)
        launch.assert_not_called()

    def test_legacy_batch_without_optional_columns(self):
        folder = app.root / "examples" / "split"
        orders = app.read_slice(folder, "orders", "S1", .75, "P3")
        weeks = app.read_slice(folder, "weeks", "S1", .75, "P3")
        orders = orders.drop(columns=["abc", "stock", "forecast", "inbound"])
        app.show_plan(self.ui, folder, {"source": "demo", "detail_seed": 20261229,
                                       "event_start": self.week.date}, weeks, orders)
        rows = self.ui.dataframe.call_args.args[0]
        self.assertNotIn("XYZ", rows)
        self.assertGreater(len(rows), 0)

    def test_no_orders_and_missing_details(self):
        for budget in (0, 100):
            ui = Mock()
            ui.selectbox.return_value = self.week.date
            weeks = self.weeks.assign(budget=budget, spent=0., free=budget, a=0, b=0, c=0)
            app.show_plan(ui, self.folder, self.meta, weeks, self.orders.iloc[:0])
            message = ui.info.call_args.args[0]
            self.assertIn("仍可能有需求", message)
            self.assertEqual("预算为零" in message, budget == 0)
            ui.download_button.assert_not_called()
        app.show_plan(self.ui, self.folder, self.meta, self.weeks, pd.DataFrame())
        self.assertIn("缺少", self.ui.warning.call_args.args[0])
        app.show_plan(self.ui, self.folder, self.meta, pd.DataFrame(), pd.DataFrame())
        self.assertIn("没有周计划", self.ui.info.call_args.args[0])

    @patch("dashboard.app.subprocess.run")
    def test_missing_uci_does_not_start_experiment(self, launch):
        with patch.object(app.Path, "is_file", return_value=False):
            batch, error = app.run_experiment("uci", 3, 75, "S1", 1, 90, 0., False)
        launch.assert_not_called()
        self.assertIsNone(batch)
        self.assertIn("python -m src.download", error)
        self.assertIn("data/raw/online_retail_II.xlsx", error)

    @patch("dashboard.app.subprocess.run")
    def test_sku_options_and_exit_message(self, launch):
        self.assertEqual(app.SKU_COUNTS, (3, 10, 30))
        for n in app.SKU_COUNTS:
            launch.return_value = subprocess.CompletedProcess([], 0)
            batch, error = app.run_experiment("demo", n, 75, "S1", 1, 90, 0., True)
            args = launch.call_args.args[0]
            self.assertEqual(args[args.index("--skus") + 1], str(n))
            self.assertIn("--split-bc", args)
            self.assertNotIn("--a-service-penalty", args)
            self.assertEqual(args[args.index("--eta-visibility") + 1], "confirmed")
            self.assertIsNone(error)
            self.assertEqual(batch.parent, app.root / "results")
        app.run_experiment("demo", 3, 0, "S1", 1, 90, .5, False, "promised", a_penalty=2.)
        args = launch.call_args.args[0]
        self.assertEqual(args[args.index("--eta-visibility") + 1], "promised")
        self.assertEqual(args[args.index("--service-penalty") + 1], "0.5")
        self.assertEqual(args[args.index("--a-service-penalty") + 1], "2.0")
        for stderr, stdout, expected in [("诊断", "日志", "诊断"), ("  ", "日志", "日志"),
                                         ("", "", "退出码 2")]:
            launch.return_value = subprocess.CompletedProcess([], 2, stdout=stdout, stderr=stderr)
            batch, error = app.run_experiment("demo", 3, 75, "S1", 1, 90, 0., False)
            self.assertIsNone(batch)
            self.assertIn(expected, error)
