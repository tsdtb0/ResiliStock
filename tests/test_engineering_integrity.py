"""Regression checks for exported supplier mappings and SQL trace completeness."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import pandas as pd

from src.data import load_sales, prepare
from src.experiment import ROOT, compute
from src.planning import market


class EngineeringIntegrity(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.out = Path(cls.tmp.name)
        cfg = json.loads((ROOT / "config/base.json").read_text(encoding="utf-8"))
        cfg["n_sku"] = 3
        cfg["suppliers"] = dict(reversed(list(cfg["suppliers"].items())))
        cls.cfg = cfg
        compute(cls.out, cfg, "demo", None, [0, .75], ["S1"], 1, "scipy", 1)
        cls.audit = (ROOT / "sql/audit.sql").read_text(encoding="utf-8")

    def check_corruption(self, statement, check):
        with closing(sqlite3.connect(":memory:")) as cx:
            with closing(sqlite3.connect(self.out / "resilistock.db")) as original:
                original.backup(cx)
            self.assertTrue(all(v == 0 for _, v in cx.execute(self.audit)))
            cx.execute(statement)
            results = dict(cx.execute(self.audit))
            self.assertGreater(results[check], 0, results)

    def test_supplier_capacity_uses_named_supplier(self):
        sales, _ = load_sales("demo", None, self.cfg)
        _, _, _, items, _, _ = prepare(sales, self.cfg)
        expected = dict(zip("ABC", market(items, self.cfg).capacity))
        suppliers = pd.read_csv(self.out / "suppliers.csv")
        self.assertEqual(dict(zip(suppliers.supplier, suppliers.weekly_cap)), expected)

    def test_missing_inventory_rows_fail_audit(self):
        self.check_corruption(
            "DELETE FROM inventory WHERE sku=(SELECT MIN(sku) FROM inventory)",
            "stock_flow",
        )

    def test_missing_week_fails_even_if_zero_budget(self):
        self.check_corruption(
            "DELETE FROM weeks WHERE budget_ratio=0 AND date=(SELECT MIN(date) FROM weeks)",
            "weekly_limits",
        )

    def test_missing_candidate_group_fails_audit(self):
        self.check_corruption(
            "DELETE FROM candidates WHERE sku=(SELECT MIN(sku) FROM candidates)",
            "candidate_count",
        )

    def test_selected_candidate_reconciles_order_units(self):
        self.check_corruption(
            "UPDATE candidates SET a=a+1 WHERE selected=1 AND budget_ratio=0",
            "candidate_count",
        )

    def test_order_quantities_reconcile_week_totals(self):
        self.check_corruption(
            "UPDATE orders SET units=units+1, unit_price=spend/(units+1)",
            "invoice_total",
        )
