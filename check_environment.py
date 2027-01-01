"""检查默认运行链路。加 --extra 可检查 PuLP/CBC、Streamlit 和 Plotly。"""
import argparse
import importlib
import sqlite3
import sys
from pathlib import Path

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--extra", action="store_true")
    args=parser.parse_args()
    print("Python", sys.version.split()[0], sys.executable)
    if sys.version_info < (3,11):
        raise SystemExit("请使用 Python 3.11 或 3.12 新建虚拟环境。")
    names=["numpy","pandas","scipy","openpyxl"]
    if args.extra:
        names+=["pulp","streamlit","plotly"]
    absent=[]
    for name in names:
        try:
            print(name, importlib.import_module(name).__version__)
        except ImportError:
            absent.append(name)
    if absent:
        file="requirements-extra.txt" if args.extra else "requirements.txt"
        raise SystemExit(f"缺少 {absent}。请执行 python -m pip install -r {file}")
    with sqlite3.connect(":memory:") as db:
        if db.execute("SELECT 1").fetchone() != (1,):
            raise SystemExit("SQLite 查询检查失败。")
    import numpy as np
    from src.planning import solve
    for engine in (["scipy","pulp"] if args.extra else ["scipy"]):
        idx, _=solve(np.array([[[0,0,0],[2,0,0]]]),np.array([[8.,1.]]),np.array([[4,6,7]]),
                     8,np.array([2,0,0]),backend=engine)
        if idx.tolist()!=[1]:
            raise SystemExit(f"{engine} 计算结果不符合预期。")
        print(engine, "整数规划检查通过")
    for f in ["config/base.json", "sql/indexes.sql", "sql/audit.sql", "sql/business_analysis.sql",
              "review.py", "src/archive.py", "dashboard/report.html"]:
        path = Path(__file__).parent / f
        if not path.is_file() or not path.read_text(encoding="utf-8").strip():
            raise SystemExit(f"缺少或空白文件 {f}。请完整解压项目目录。")
    print("ResiliStock 环境检查通过")
if __name__=="__main__":
    main()
