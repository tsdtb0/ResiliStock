"""在临时副本中制造错误，验证命令退出码与只读边界。"""
import io
import json
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

import review
from src.archive import ARCHIVES
from src.experiment import ROOT, compute


def cli(*args):
    return subprocess.run([sys.executable, str(ROOT / "review.py"), *map(str, args)],
                          capture_output=True, text=True, cwd=ROOT)


class Review(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.db = self.folder / "resilistock.db"

    def batch(self):
        cfg = json.loads((ROOT / "config/base.json").read_text(encoding="utf-8"))
        compute(self.folder, dict(cfg, n_sku=3), "demo", None, [.75], ["S1"], 2, "scipy", 1)

    def review(self, success, message):
        def snapshot():
            return {p.relative_to(self.folder): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
                    for p in self.folder.rglob("*")}

        before = snapshot()
        output = io.StringIO()
        with patch.object(sys, "argv", ["review.py", str(self.folder)]), \
                redirect_stderr(output), redirect_stdout(output):
            self.assertEqual(review.main(), 0 if success else 1, output.getvalue())
        self.assertIn(message, output.getvalue())
        self.assertEqual(before, snapshot())

    def test_database_cli_and_tampering(self):
        self.batch()
        self.review(True, "数据库验收通过")
        with closing(sqlite3.connect(self.db)) as cx:
            cx.execute("UPDATE runs SET total_cost=total_cost+100 WHERE policy='P3'")
            cx.commit()
        failure = cli(self.folder)
        self.assertEqual(failure.returncode, 1)
        self.assertIn("cost_identity", failure.stderr)
        self.assertNotIn("数据库验收通过", failure.stdout)
        self.review(False, "cost_identity")

    def test_missing_group_and_details(self):
        self.batch()
        with closing(sqlite3.connect(self.db)) as cx:
            cx.execute("DELETE FROM runs WHERE seed=(SELECT MAX(seed) FROM runs)")
            cx.commit()
        self.review(False, "记录数")
        with closing(sqlite3.connect(self.db)) as cx:
            cx.execute("DELETE FROM inventory WHERE rowid=1")
            cx.commit()
        self.review(False, "stock_flow")

    def test_missing_corrupt_and_unfinished(self):
        self.review(False, "找不到")
        self.assertFalse(self.db.exists())
        self.db.write_bytes(b"broken database")
        self.review(False, "无法读取数据库")
        Path(str(self.db) + "-wal").write_bytes(b"pending")
        self.review(False, "事务文件")

    def test_missing_or_partial_sql(self):
        self.batch()
        with patch.object(review, "ROOT", self.folder):
            self.review(False, "audit.sql")
            (self.folder / "sql").mkdir()
            (self.folder / "sql/audit.sql").write_text(
                "SELECT 'stock_flow' item, 0 errors", encoding="utf-8")
            self.review(False, "六项")

    def test_published_archive_cli(self):
        result = cli("--archive")
        self.assertEqual(result.returncode, 0, result.stderr)
        for name in ARCHIVES:
            self.assertIn(name + " · ", result.stdout)
        self.assertIn("未重新执行 SQL", result.stdout)
        self.assertIn("无 SQL 审计记录", result.stdout)
        self.assertNotIn("数据库验收通过", result.stdout)

    def test_archive_tampering(self):
        source = ROOT / "examples/split"
        for file in ("run.json", "audit.csv", "runs.csv", "summary.csv"):
            shutil.copyfile(source / file, self.folder / file)
        for file, column in (("runs", "premium"), ("runs", "delta_cost"),
                             ("summary", "fill_a"), ("audit", "errors"),
                             ("runs", None), ("audit", None), ("summary", None)):
            with self.subTest(file=file, column=column):
                path = self.folder / (file + ".csv")
                frame = pd.read_csv(source / path.name)
                if column:
                    frame.loc[0, column] += 1
                else:
                    frame = frame.iloc[1:]
                frame.to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    review.check_archive(self.folder)
                shutil.copyfile(source / path.name, path)
        (self.folder / "summary.csv").unlink()
        self.assertNotEqual(cli("--archive", self.folder).returncode, 0)
        self.assertFalse(self.db.exists())

    def test_eta_mismatched_pairs(self):
        folder = self.folder / "eta_sensitivity"
        folder.mkdir()
        source = ROOT / "examples/eta_sensitivity"
        shutil.copyfile(source / "study.json", folder / "study.json")
        frame = pd.read_csv(source / "runs.csv")
        frame.iloc[:-1].to_csv(folder / "runs.csv", index=False)
        with self.assertRaisesRegex(ValueError, "记录数"):
            review.check_archive(folder)
