"""回归测试不依赖网络和真实工作簿。"""
import io
import json
from unittest import TestCase
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.data import load_sales, prepare
from src.download import NAME, workbook
from src.experiment import ROOT
from src.forecast import intermittent, predict, validate
from src.metrics import inventory_health, supplier_performance
from src.planning import market, evaluate
from src.sensitivity import xyz_counts


class Research(TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = json.loads((ROOT/"config/base.json").read_text())
        cfg["n_sku"] = 3
        sales, _ = load_sales("demo", None, cfg)
        _, cls.val, cls.test, cls.sku, cls.y, _ = prepare(sales, cfg)
        cls.m = market(cls.sku, cfg)

    def test_download_rejects_unexpected_version(self):
        archive = io.BytesIO()
        with ZipFile(archive, "w") as z:
            z.writestr(NAME, b"modified")
        with self.assertRaises(ValueError):
            workbook(archive.getvalue())

    def test_intermittent_demand(self):
        y = np.array([[0,0],[8,0],[0,0],[8,0],[0,0]])
        c, s = intermittent(y)
        np.testing.assert_allclose(c, [4,0])
        np.testing.assert_allclose(s, [3.76,0])
        np.testing.assert_allclose(predict(y, np.array([2,3])), [4,0])

    def test_first_interval_and_smoothing(self):
        c, _ = intermittent(np.array([[4],[0],[0],[8]]), alpha=.5)
        np.testing.assert_allclose(c, [3])

    def test_extended_no_lookahead(self):
        left = validate(self.y, self.val, self.test, self.sku, True)
        future = self.y.copy()
        future[self.test:] += 10000
        right = validate(future, self.val, self.test, self.sku, True)
        pd.testing.assert_frame_equal(left[1],right[1])
        self.assertEqual(set(left[1].model), {"MA28","SES","Croston","SBA"})
        self.assertTrue(left[1].groupby("sku").chosen.sum().eq(1).all())

    def test_service_shadow_price(self):
        n = len(self.sku)
        def estimate(target, penalty):
            return evaluate(np.zeros((n,1,3),int),self.m,np.zeros(n),np.zeros((28,n)),
                            np.ones((56,n)),np.ones(n),self.m.lead,
                            np.random.default_rng(7),2,target,penalty)
        base = estimate(.90,0)
        np.testing.assert_allclose(estimate(.90,2)-base,28*.90*200)
        np.testing.assert_allclose(estimate(0,2),base)

    def test_inventory_health_zero_demand(self):
        row = dict(budget_ratio=.75, scenario="S0", policy="P3", seed=1, sku="X",
                   demand=0, filled=0, lost=0, closing=10)
        items = pd.DataFrame([dict(sku="X",abc="A",xyz="Z",cost_pence=230)])
        r = inventory_health(pd.DataFrame([row]),items).iloc[0]
        self.assertTrue(np.isnan(r["fill"]))
        self.assertEqual(r.mean_value,23)

    def test_delayed_promise_weighted_by_units(self):
        row = dict(budget_ratio=.75, scenario="S3", policy="P3", seed=1,
                   supplier="B", date="2011-08-29",spend=10)
        meta = dict(event_start="2011-08-29",event_last="2011-09-11",config={"end":"2011-09-12"})
        df = pd.DataFrame([dict(row,eta="2011-09-12",units=3,sku="a"),
                           dict(row,eta="2011-09-13",units=1,sku="b")])
        suppliers = pd.DataFrame([dict(supplier="B",lead=7)])
        p = supplier_performance(df,suppliers,meta).iloc[0]
        self.assertEqual((p.on_time,p.mean_lead,p.end_inbound),(.75,14.25,1))
        self.assertTrue(supplier_performance(df.iloc[:0],suppliers,meta).empty)

    def test_xyz_boundaries(self):
        counts = xyz_counts(pd.DataFrame({"weekly_cv":[.5,1,1.01]}))
        self.assertEqual(counts.iloc[1][["X","Y","Z"]].tolist(),[1,1,1])
