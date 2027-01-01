"""核验完整批次的 SQLite 数据库，或只核对公开归档的记录。"""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
import sys

import pandas as pd

from src.archive import check_audit, check_batch, check_archive, read_json

ROOT = Path(__file__).resolve().parent


def review_database(folder):
    db = folder / "resilistock.db"
    if not db.is_file():
        raise ValueError(f"找不到 {db}。请检查批次路径。公开样例请使用 python review.py --archive {folder}")
    # 只接受已落盘的完整快照。immutable 不读取 WAL，故须先排除未合入的事务。
    db = db.resolve()
    for suffix in ("-wal", "-journal"):
        sidecar = Path(str(db) + suffix)
        if sidecar.is_file() and sidecar.stat().st_size:
            raise ValueError(f"存在事务文件 {sidecar.name}。请先正常关闭写入程序，再核对已完成的批次。")
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as cx:
        cx.execute("PRAGMA query_only=ON")
        if cx.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("SQLite 完整性检查未通过，请恢复完整批次。")
        sql = ROOT / "sql"
        audit = pd.read_sql_query((sql / "audit.sql").read_text(encoding="utf-8"), cx)
        print(audit.to_string(index=False))
        check_audit(audit)
        # 即使整个种子或情景一起缺失，也要能检出。
        runs = pd.read_sql_query("SELECT * FROM runs", cx)
        summary = pd.read_sql_query("SELECT * FROM summary", cx)
        check_batch(runs, read_json(folder / "run.json"), summary)
        for section in (sql / "business_analysis.sql").read_text(encoding="utf-8").split(";"):
            if section.strip():
                print("\n" + section.strip().splitlines()[0])
                print(pd.read_sql_query(section, cx).to_string(index=False))
    print(f"数据库验收通过 · 已只读执行 6 项 SQL 审计，核对 {len(runs)} 条回放及汇总。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", help="完整批次或单个公开样例目录")
    parser.add_argument("--archive", action="store_true", help="检查归档一致性，省略目录时检查全部公开样例")
    args = parser.parse_args()
    if not args.archive and args.folder is None:
        parser.error("请指定完整批次目录，或使用 --archive 核对公开样例。")
    folder = (args.folder or ROOT / "examples").resolve()
    try:
        if args.archive:
            check_archive(folder)
        else:
            review_database(folder)
    except (sqlite3.Error, pd.errors.DatabaseError) as exc:
        print(f"验收失败 · {folder} · 无法读取数据库或执行 SQL，请核对批次完整性和查询文件。{exc}",
              file=sys.stderr)
        return 1
    except (OSError, KeyError, TypeError, ValueError, AttributeError, IndexError, OverflowError) as exc:
        print(f"验收失败 · {folder} · {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
