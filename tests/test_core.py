"""项目根目录执行 python -m unittest discover -s tests -v。"""
from pathlib import Path
from contextlib import closing
from unittest import TestCase
from unittest.mock import patch
from tempfile import TemporaryDirectory
import itertools
import json
import sqlite3
import numpy as np
import pandas as pd
from src.data import clean, generate, load_sales, prepare
from src.forecast import validate
from src.planning import market, solve, evaluate, candidates
from src.experiment import ROOT, compute
from src.simulation import simulate, environment, recover, conditions
from src.publish import publish


class Study(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = json.loads((ROOT/"config/base.json").read_text())
        cls.cfg.update(n_sku=3, planning_draws=2)
        cls.sales, cls.log = load_sales("demo", None, cls.cfg)
        days, val, test, sku, y, daily = prepare(cls.sales, cls.cfg)
        cls.days, cls.val, cls.test, cls.sku, cls.y, cls.daily = days, val, test, sku, y, daily
        cls.winner, cls.acc = validate(y, val, test, sku)
        cls.m = market(sku, cls.cfg)
        cls.data = (days, test, y, cls.m, cls.winner)

    def test_clean_reconciles(self):
        r = self.log.iloc[0]
        self.assertEqual(r.input_rows-r.kept_rows, 4)
        self.assertEqual(len(self.daily), 365*3)
        self.assertTrue(self.daily.qty.ge(0).all())
        self.assertEqual(len(self.acc[self.acc.chosen]), 3)

    def test_uci_names_and_overlap(self):
        sample = generate(self.cfg).iloc[:8]
        other = sample.rename(columns={"Price":"UnitPrice", "Invoice":"InvoiceNo"})
        with TemporaryDirectory() as td, patch("src.data.pd.ExcelFile") as mock:
            path = Path(td)/"source.xlsx"
            path.touch()
            mock.return_value.sheet_names=["previous","current"]
            mock.return_value.parse.side_effect=[sample,other]
            sales, logs = load_sales("uci",path,self.cfg)
            self.assertEqual(len(sales),8)
            self.assertEqual(logs.overlap_removed.sum(),8)

    def test_uci_missing_no_fallback(self):
        with self.assertRaises(FileNotFoundError):
            load_sales("uci",Path("not_a_real_file.xlsx"),self.cfg)
        with self.assertRaises(ValueError):
            clean(pd.DataFrame({"sku":[123]}),self.cfg)

    def test_no_future_selection(self):
        tampered = self.sales.copy()
        tampered.loc[tampered.date >= self.cfg["test"], ["qty","revenue"]] *= 10
        _,val,test,sku,y,_ = prepare(tampered,self.cfg)
        pd.testing.assert_frame_equal(sku,self.sku)
        _,acc = validate(y,val,test,sku)
        pd.testing.assert_frame_equal(acc, self.acc)

    def test_initial_order_no_future(self):
        x = list(self.data)
        x[2] = self.y.copy()
        x[2][self.test:] *= 5
        def first(data):
            _,logs=simulate("P3","S0",.75,192,data,self.cfg,"scipy",True)
            return [r for r in logs["candidates"] if r["date"] == self.cfg["test"]]
        self.assertEqual(first(self.data),first(x))

    def test_constraints_and_exact_tiny_solution(self):
        plans = np.array([[[0,0,0],[1,0,0],[0,1,0]],[[0,0,0],[1,0,0],[0,0,1]]])
        scores = np.array([[40,29,21],[66,34,12]])
        costs = np.array([[5,7,10],[5,7,10]])
        caps = np.array([1,1,1])
        for b in (0,5,12,17):
            chosen,spend = solve(plans,scores,costs,b,caps,gap=0)
            best = min(scores[0,x]+scores[1,y] for x,y in itertools.product(range(3),repeat=2)
                if spend[0,x]+spend[1,y] <= b and np.all(plans[0,x]+plans[1,y] <= caps))
            self.assertEqual(scores[np.arange(2),chosen].sum(),best)

    def test_scenario_paths(self):
        req, hit, lag = environment(self.cfg,self.m,"S4",self.y,self.test,99)
        normal, _, baseline = environment(self.cfg,self.m,"S0",self.y,self.test,99)
        np.testing.assert_array_equal(lag, baseline)
        self.assertEqual(hit.sum(),14)
        self.assertGreater(req.sum(),normal.sum())
        np.testing.assert_array_equal(req[self.test:][~hit],normal[self.test:][~hit])
        cap, lead, budget = conditions(self.m,"S4",True,100)
        self.assertEqual((cap[0],budget),(0,80))
        _, lead, _ = conditions(self.m,"S3",True,100)
        np.testing.assert_array_equal(lead,[21,14,2])

    def test_stock_and_reproducibility(self):
        def run():
            return simulate("P3","S4",.75,63,self.data,self.cfg,"scipy",True)
        stats,logs=run()
        self.assertAlmostEqual(run()[0]["total_cost"],stats["total_cost"])
        for r in logs["inventory"]:
            self.assertEqual(r["opening"]+r["received"],r["closing"]+r["filled"])
            self.assertEqual(r["demand"],r["lost"]+r["filled"])
        for r in logs["weeks"]:
            self.assertLessEqual(r["spent"],r["budget"])
            if "2011-08-29" <= r["date"] <= "2011-09-11":
                self.assertEqual(r["a"],0)

    def test_no_quota(self):
        for policy in ["P1","P2","P3"]:
            stats,logs=simulate(policy,"S1",0.,3,self.data,self.cfg,"scipy",True)
            self.assertEqual(stats["spend"],0)
            self.assertFalse(logs["orders"])

    def test_censored_recovery(self):
        req = np.ones(24)
        hit = np.arange(24)<14
        self.assertEqual(recover(req,req,hit,.95), (0,"recovered"))
        self.assertEqual(recover(req,req*0,hit,.95)[1],"censored")
        self.assertEqual(recover(req,req,~np.ones(24,dtype=bool),.95)[1],"na")

    def test_split_is_optional(self):
        n = len(self.sku)
        args = (self.m,np.zeros(n,dtype=int),np.zeros((28,n),dtype=int),np.ones(n)*3,
                np.array([0,100,100]),self.m.lead)
        base = candidates(*args)
        extended = candidates(*args,split_bc=True)
        np.testing.assert_array_equal(extended[:,:base.shape[1]],base)
        self.assertTrue(((extended[:,:,1]>0) & (extended[:,:,2]>0)).any())
        self.assertEqual(extended[:,:,0].sum(),0)

    def test_zero_demand_score(self):
        n = len(self.sku)
        empty = np.zeros((n,1,3),dtype=int)
        result = evaluate(empty,self.m,np.zeros(n),np.zeros((28,n)),np.zeros((56,n)),
                          np.zeros(n),self.m.lead,np.random.default_rng(5),2)
        np.testing.assert_array_equal(result,0)

    def test_exports(self):
        with TemporaryDirectory() as td:
            out = Path(td)
            compute(out,self.cfg,"demo",None,[0,.75],["S0"],1,"scipy",1)
            publish(out)
            self.assertTrue((out/"report.md").exists())
            page=(out/"dashboard.html").read_text(encoding="utf-8")
            self.assertNotIn("__DATA_JSON__",page)
            self.assertNotIn("NaN",page)
            with closing(sqlite3.connect(out/"resilistock.db")) as cx:
                self.assertEqual(cx.execute("SELECT count(*) FROM runs").fetchone()[0],6)
                self.assertEqual(cx.execute("PRAGMA integrity_check").fetchone()[0],"ok")
