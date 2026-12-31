"""CLI 输入契约，以及无效/失败实验不会留下批次或改写已有结果。"""
import copy
import io
import json
import sys
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import run


class CliConfig(TestCase):
    def setUp(self):
        self.cfg = json.loads((run.ROOT / "config/base.json").read_text(encoding="utf-8"))
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = self.root / "params.json"

    def write(self, cfg):
        self.config.write_text(json.dumps(cfg), encoding="utf-8")

    def launch(self):
        argv = ["run.py", "--config", str(self.config), "--skus", "3",
                "--scenes", "S1", "--name", "test"]
        with patch.object(run, "ROOT", self.root), patch.object(sys, "argv", argv):
            with redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit) as failure:
                    run.main()
                self.assertEqual(failure.exception.code, 2)
        self.assertNotIn("Traceback", err.getvalue())
        return err.getvalue()

    def test_historical_config(self):
        for source in (run.ROOT / "examples").glob("*/run.json"):
            meta = json.loads(source.read_text(encoding="utf-8"))
            cfg = meta["config"]
            with self.subTest(source=source):
                before = copy.deepcopy(cfg)
                run.validate_config(cfg, meta["repeats"])
                self.assertEqual(cfg, before)
        run.validate_config(self.cfg, 1)

    def test_rejects_bad_config_before_run(self):
        variants = [
            ("planning_draws", 1.5), ("event_offset", 1.5), ("seed", -1),
            ("seed", 2**63), ("event_days", True), ("loss_factor", float("inf")),
            ("holding_rate", float("nan")), ("forecast_set", "typo"),
            ("split_bc", "false"), ("validation", "2010-12-02"),
            ("test", "2011-13-01"), ("end", "2011-08-31"),
            ("min_active_days", None), ("unknown_parameter", 1),
        ]
        for field, value in variants:
            with self.subTest(field=field, value=value):
                cfg = dict(self.cfg, **{field: value})
                self.write(cfg)
                with patch.object(run, "compute") as compute:
                    self.assertIn(field, self.launch())
                    compute.assert_not_called()
                self.assertFalse((self.root / "results").exists())

    def test_missing_or_malformed_json(self):
        for cfg in ([], {"seed": 1}):
            self.write(cfg)
            with patch.object(run, "compute") as compute:
                self.assertIn("配置", self.launch())
                compute.assert_not_called()
        self.config.write_text("{", encoding="utf-8")
        with patch.object(run, "compute") as compute:
            self.assertIn("配置", self.launch())
            compute.assert_not_called()
        self.assertFalse((self.root / "results").exists())

    def test_rejects_nonfinite_supplier_factor(self):
        self.cfg["suppliers"]["A"]["factor"] = float("inf")
        self.write(self.cfg)
        with patch.object(run, "compute") as compute:
            self.assertIn("suppliers.A.factor", self.launch())
            compute.assert_not_called()
        self.assertFalse((self.root / "results").exists())

    def test_run_failure_removes_only_new_batch(self):
        self.write(self.cfg)
        existing = self.root / "results" / "existing"
        existing.mkdir(parents=True)
        marker = existing / "run.json"
        marker.write_text("original", encoding="utf-8")

        def fail(out, *args):
            (out / "partial.csv").write_text("partial", encoding="utf-8")
            raise RuntimeError("模拟运行失败")

        with patch.object(run, "compute", side_effect=fail):
            self.assertIn("模拟运行失败", self.launch())
        self.assertFalse((self.root / "results" / "test").exists())
        self.assertEqual(marker.read_text(encoding="utf-8"), "original")

    def test_existing_same_name_is_not_modified(self):
        self.write(self.cfg)
        existing = self.root / "results" / "test"
        existing.mkdir(parents=True)
        marker = existing / "run.json"
        marker.write_text("original", encoding="utf-8")
        with patch.object(run, "compute") as compute:
            self.assertIn("已存在", self.launch())
            compute.assert_not_called()
        self.assertEqual(marker.read_text(encoding="utf-8"), "original")
