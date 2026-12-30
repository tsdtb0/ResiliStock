"""比较基础 P3 和新增 B+C 拆单选项的 P3，只匹配共同预算、场景和种子。"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd


def read(folder):
    meta = json.loads((folder/"run.json").read_text(encoding="utf-8"))
    runs = pd.read_csv(folder/"runs.csv")
    return meta, runs


def compare(left, right):
    a, x = read(left)
    b, y = read(right)
    if a["config"].get("split_bc",False) or not b["config"].get("split_bc",False):
        raise ValueError("第一个批次应使用默认方案，第二个批次应启用 --split-bc。")
    if any(a[k]!=b[k] for k in ("source","source_sha256","backend")):
        raise ValueError("输入数据或求解后端不一致。")
    if a.get("forecast_models", ["MA28", "SES"]) != b.get("forecast_models", ["MA28", "SES"]):
        raise ValueError("两批预测模型集合不同。")
    baseline = {k:v for k,v in a["config"].items() if k!="split_bc"}
    alternative = {k:v for k,v in b["config"].items() if k!="split_bc"}
    if baseline != alternative:
        raise ValueError("本对照只允许改变 B+C 候选设置。")
    ix = ["scenario","budget_ratio","seed","policy"]
    z = y.merge(x,on=ix,validate="one_to_one",suffixes=("_new","_base"))
    if len(z)!=len(y):
        raise ValueError("基础实验未覆盖所有对照种子或情景。")
    unchanged=z.policy.isin(["P1","P2"])
    for field in ["demand","total_cost","fill","premium"]:
        if not np.allclose(z.loc[unchanged,field+"_base"],z.loc[unchanged,field+"_new"],equal_nan=True):
            raise ValueError("两组的基准策略结果不一致，请核查输入。")
    p=z[z.policy=="P3"].copy()
    for k in ["total_cost","holding","premium","lost_margin","fill","fill_a","spend","emergency","avg_inventory"]:
        scale = 100 if k in ["fill","fill_a","emergency"] else 1
        p[k+("_pp" if scale == 100 else "_gbp")] = scale*(p[k+"_new"]-p[k+"_base"])
    cols=[k for k in p if k.endswith(("_gbp","_pp")) and k not in ("delta_fill_pp",)]
    print("差值均为新增拆单候选减基础方案。pp 为百分点，gbp 为英镑。")
    print(p.groupby(["scenario","budget_ratio"])[cols].mean().round(4).to_string())
    print("样本数",len(p),"相关成本下降次数",int((p.total_cost_gbp<0).sum()),
          "满足率上升次数",int((p.fill_pp>0).sum()))
    return p[ix+cols]


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("base", type=Path)
    args.add_argument("split", type=Path)
    entered=args.parse_args()
    compare(entered.base,entered.split)
