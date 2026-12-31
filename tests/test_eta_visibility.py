"""到货信息可见性回归：默认兼容，在途估计只基于已观测状态。"""
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.data import load_sales, prepare
from src.experiment import ROOT
from src.forecast import validate
from src.planning import market
from src.simulation import environment, promised_incoming, simulate


class EtaVisibility(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = json.loads((ROOT / "config/base.json").read_text())
        cls.cfg.update(n_sku=3, planning_draws=2)
        sales, _ = load_sales("demo", None, cls.cfg)
        days, val, test, sku, y, _ = prepare(sales, cls.cfg)
        winner, _ = validate(y, val, test, sku)
        cls.data = (days, test, y, market(sku, cls.cfg), winner)

    def test_promised_and_overdue_dates(self):
        qty = np.array([2, 3])
        pending = [(14, qty)]
        self.assertEqual(promised_incoming(7, pending, 2)[7].tolist(), [2, 3])
        self.assertEqual(promised_incoming(14, pending, 2)[4].tolist(), [2, 3])
        self.assertEqual(promised_incoming(18, pending, 2)[2].tolist(), [2, 3])
        self.assertEqual(promised_incoming(20, pending, 2)[1].tolist(), [2, 3])
        self.assertEqual(promised_incoming(21, [], 2).sum(), 0)

    def test_hidden_late_date_does_not_change_planning_input(self):
        days, test, y, m, winner = self.data
        n = len(m.names)
        seed = 31

        def replay(visibility, first_order_delay):
            req, event, lags = environment(self.cfg, m, "S0", y, test, seed)
            lags[0, 0] = first_order_delay
            inputs = []

            def order(market, stock, incoming, fc, history, budget, caps, lead, seed, cfg, backend):
                inputs.append((stock.copy(), incoming.copy()))
                qty = np.zeros((n, 3), dtype=int)
                if len(inputs) == 1:
                    qty[0, 0] = 1
                return qty, None

            with patch("src.simulation.environment", return_value=(req, event, lags)), \
                    patch("src.simulation.optimize", side_effect=order):
                simulate("P3", "S0", .75, seed, self.data,
                         dict(self.cfg, eta_visibility=visibility), "scipy")
            return inputs

        # Both shipments promise day 14 and remain in transit at the day-14 decision.
        first = replay("promised", 3)
        second = replay("promised", 6)
        for week in range(3):
            np.testing.assert_array_equal(first[week][0], second[week][0])
            np.testing.assert_array_equal(first[week][1], second[week][1])
        self.assertEqual(first[1][1][7, 0], 1)
        self.assertEqual(first[2][1][4, 0], 1)
        self.assertEqual(first[3][1].sum(), 0)  # Both shipments arrived by day 21.

        # The legacy assumption explicitly announces the realized ETA after order.
        confirmed_first = replay("confirmed", 3)
        confirmed_second = replay("confirmed", 6)
        self.assertFalse(np.array_equal(confirmed_first[1][1], confirmed_second[1][1]))

    def test_default_matches_confirmed(self):
        for policy in ("P1", "P2", "P3"):
            base, logs = simulate(policy, "S1", .75, 31, self.data, self.cfg, "scipy", True)
            explicit, other_logs = simulate(policy, "S1", .75, 31, self.data,
                                            dict(self.cfg, eta_visibility="confirmed"), "scipy", True)
            self.assertEqual(base, explicit)
            self.assertEqual(logs, other_logs)

    def test_greedy_uses_same_visible_quantity(self):
        for policy in ("P1", "P2"):
            _, old = simulate(policy, "S1", .75, 31, self.data, self.cfg, "scipy", True)
            _, new = simulate(policy, "S1", .75, 31, self.data,
                              dict(self.cfg, eta_visibility="promised"), "scipy", True)
            self.assertEqual(old, new)

    def test_study_help_without_local_workbook(self):
        import subprocess
        import sys
        from src.experiment import ROOT

        result = subprocess.run([sys.executable, "-m", "src.eta_sensitivity", "--help"],
                                cwd=ROOT, capture_output=True, text=True, check=True)
        for option in ("--input", "--output", "--reps"):
            self.assertIn(option, result.stdout)
