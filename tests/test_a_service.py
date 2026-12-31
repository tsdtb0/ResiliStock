"""A 类服务软惩罚的计量单位、命令行与回放核账。"""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

import run
from src.a_service import EARLY, LATE, PRICES, ROOT, TARGET, paired
from src.planning import evaluate, market


class ServicePricing(TestCase):
    def setUp(self):
        self.cfg = json.loads((ROOT / "config/base.json").read_text(encoding="utf-8"))

    def test_price_units_and_classes(self):
        items = pd.DataFrame({"abc": list("ABC"), "cost_pence": 60, "reference_price": 1.,
                              "mean": 1., "sd": 0.})
        m = market(items, self.cfg)
        m.prob[:] = 1
        options = np.zeros((3, 2, 3), dtype=int)
        options[:, 1, 2] = 30

        def score(**kwargs):
            return evaluate(options, m, np.zeros(3), np.zeros((28, 3)), np.ones((56, 3)),
                            np.ones(3), m.lead, np.random.default_rng(21), 3, **kwargs)

        # 空单缺 28 件，超过允许缺货 25.2 件。C 供货两天到，缺 2 件仍在容许量内。
        old = score()
        np.testing.assert_array_equal(old, score(a_penalty=0))
        np.testing.assert_allclose(score(a_penalty=2) - old, [[5040, 0], [0, 0], [0, 0]])
        np.testing.assert_allclose(score(penalty=.5) - old, [[1260, 0]] * 3)
        np.testing.assert_allclose(score(penalty=.5, a_penalty=2) - old,
                                   [[6300, 0], [1260, 0], [1260, 0]])
        np.testing.assert_array_equal(score(a_penalty=2, target=0), old)

    def test_validation(self):
        for invalid in (-.01, True, None, "2", float("nan"), float("inf")):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "a_service_penalty"):
                run.validate_config(dict(self.cfg, a_service_penalty=invalid), 1)
        for value in (0, .5, 2):
            run.validate_config(dict(self.cfg, a_service_penalty=value), 1)
        with patch.object(sys, "argv", ["run.py", "--a-service-penalty", "nan"]), \
                patch.object(run, "compute") as compute, redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit) as error:
            run.main()
        self.assertEqual(error.exception.code, 2)
        compute.assert_not_called()

    def test_cli_zero_and_accounting(self):
        with TemporaryDirectory() as temp, patch.object(run, "ROOT", Path(temp)):
            outputs = []
            for label, price in (("default", None), ("zero", 0), ("a", 2)):
                args = ["run.py", "--name", label, "--skus", "10", "--scenes", "S1",
                        "--config", str(ROOT / "config/base.json")]
                if price is not None:
                    args += ["--a-service-penalty", str(price)]
                with patch.object(sys, "argv", args), redirect_stdout(io.StringIO()):
                    run.main()
                folder = Path(temp) / "results" / label
                config = json.loads((folder / "run.json").read_text(encoding="utf-8"))["config"]
                self.assertEqual(config.get("a_service_penalty"), price)
                if price:
                    self.assertIn("A 类", (folder / "report.md").read_text(encoding="utf-8"))
                outputs.append(pd.read_csv(folder / "runs.csv"))
                self.assertTrue(pd.read_csv(folder / "audit.csv").errors.eq(0).all())
            default, zero, protected = outputs
            pd.testing.assert_frame_equal(default, zero)
            pd.testing.assert_frame_equal(default[default.policy != "P3"],
                                          protected[protected.policy != "P3"])
            np.testing.assert_allclose(protected.total_cost,
                                       protected.holding + protected.lost_margin + protected.premium,
                                       rtol=0, atol=3e-8)


class ServiceStudy(TestCase):
    folder = ROOT / "examples/a_service"

    def test_published_results(self):
        study = json.loads((self.folder / "study.json").read_text(encoding="utf-8"))
        self.assertEqual((TARGET, PRICES), (.9, (.5, 2.)))
        self.assertEqual(study["service_target"], TARGET)
        self.assertEqual(study["a_service_penalties"], list(PRICES))
        self.assertEqual(study["service_penalty"], 0)
        cfg = json.loads((EARLY / "run.json").read_text(encoding="utf-8"))["config"]
        seeds = range(cfg["seed"], cfg["seed"] + 30)
        self.assertEqual(study["seeds"], list(seeds))
        runs = pd.read_csv(self.folder / "runs.csv")
        self.assertEqual(len(runs), 240)
        np.testing.assert_allclose(runs.total_cost, runs.holding + runs.lost_margin + runs.premium,
                                   atol=3e-8, rtol=0)
        checks = pd.read_csv(self.folder / "audit.csv")
        self.assertTrue(checks.errors.eq(0).all())
        self.assertEqual(len(checks), 24)
        limits = pd.read_csv(self.folder / "limits.csv")
        self.assertEqual(len(limits), 8)
        pieces = []
        for window, folder in (("late", LATE), ("early", EARLY)):
            baseline = pd.read_csv(folder / "runs.csv")
            meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
            budget = round(.75 * meta["normal_spend"] * 100)
            bounds = limits[limits.window == window]
            for scene in ("S1", "S4"):
                pair = bounds[bounds.scenario == scene].sort_values("cap_a")
                self.assertEqual(pair.cap_a.iloc[0], 0)
                self.assertGreater(pair.cap_a.iloc[1], 0)
                np.testing.assert_allclose(pair.budget * 100,
                                           [budget if scene == "S1" else budget * 80 // 100, budget])
            for price in PRICES:
                def group(frame):
                    return frame[frame.window.eq(window) & frame.a_service_penalty.eq(price)]
                self.assertEqual(set(group(checks).item), {"stock_flow", "weekly_limits",
                                                           "paired_demand", "invoice_total",
                                                           "candidate_count", "cost_identity"})
                sample = group(runs)
                stats = paired(sample, baseline, seeds)
                pieces.append(stats.assign(a_service_penalty=price, window=window))
        actual = pd.read_csv(self.folder / "comparison.csv")
        pd.testing.assert_frame_equal(actual, pd.concat(pieces, ignore_index=True),
                                      atol=1e-7, rtol=0)

    def test_pairing_rejects_bad_inputs(self):
        rows = pd.read_csv(self.folder / "runs.csv")
        rows = rows[rows.window.eq("late") & rows.a_service_penalty.eq(.5)]
        baseline = pd.read_csv(LATE / "runs.csv")
        seeds = sorted(rows.seed.unique())
        for bad in (rows.iloc[1:], rows.assign(demand=rows.demand + 1),
                    rows.assign(seed=seeds[0]), rows.assign(fill_a=np.nan)):
            with self.assertRaises(ValueError):
                paired(bad, baseline, seeds)
        pd.testing.assert_frame_equal(paired(rows, baseline, seeds),
                                      paired(rows.iloc[::-1], baseline.iloc[::-1], seeds))
