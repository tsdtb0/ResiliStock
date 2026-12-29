"""只读执行项目预设 SQL 查询。"""
from pathlib import Path
import sys
import sqlite3
import pandas as pd

if __name__ == "__main__":
    if len(sys.argv)!=2:
        raise SystemExit("用法为 python review.py results/批次名")
    db = Path(sys.argv[1])/"resilistock.db"
    if not db.is_file():
        raise SystemExit(f"没有找到 {db}，先运行一批实验。")
    folder = Path(__file__).parent/"sql"
    with sqlite3.connect(db.resolve().as_uri()+"?mode=ro", uri=True) as cx:
        for filename in ("audit.sql","business_analysis.sql"):
            sql = (folder/filename).read_text(encoding="utf-8")
            for section in sql.split(";"):
                if section.strip():
                    print("\n"+section.strip().splitlines()[0])
                    print(pd.read_sql_query(section,cx).to_string(index=False))
