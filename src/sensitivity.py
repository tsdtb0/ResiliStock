"""对同一组 UCI 销量逐项改变 P3 的规划假设，按固定损失单价评价。"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_sales, prepare, digest
from .experiment import ROOT
from .forecast import validate
from .planning import market
from .simulation import simulate

VARIANTS = {
    "base": {},
    "basic_forecast": {"forecast_set": "basic"},
    "no_C": {"capacity_C": 0.0},
    "loss_half": {"loss_factor": 0.5},
    "loss_high": {"loss_factor": 1.5},
    "service_90": {"service_target": 0.90, "service_penalty": 2.0},
    "split_BC": {"split_bc": True},
}


def analyse(sales, cfg, repeats):
    days, val, test, sku, y, _ = prepare(sales, cfg)
    ranks = {}
    for extended in (True, False):
        ranks[extended], _ = validate(y, val, test, sku, extended)
    rows = []
    for name, changes in VARIANTS.items():
        params = copy.deepcopy(cfg)
        params.update(changes)
        if "capacity_C" in params:
            params["suppliers"]["C"]["capacity_share"] = params.pop("capacity_C")
        m = market(sku, params)
        extended = params.get("forecast_set", "extended") == "extended"
        for seed in range(params["seed"], params["seed"] + repeats):
            r, _ = simulate("P3", "S1", .75, seed, (days, test, y, m, ranks[extended]),
                            params, "scipy")
            common = r["holding"] + r["premium"] + r["lost_margin"] / params["loss_factor"]
            rows.append(dict(variant=name, seed=seed, cost=common, fill=r["fill"],
                             fill_a=r["fill_a"], inventory=r["avg_inventory"],
                             emergency=r["emergency"], lost=r["demand"]-r["filled"],
                             recovered=int(r["recovery"]=="recovered"), ttr=r["ttr"]))
        print("完成敏感性对照", name, flush=True)
    raw = pd.DataFrame(rows)
    base = raw[raw.variant=="base"].set_index("seed")
    raw["delta_cost"] = raw.cost - raw.seed.map(base.cost)
    raw["delta_fill_pp"] = 100 * (raw.fill - raw.seed.map(base.fill))
    return raw


def xyz_counts(products):
    cv = products.weekly_cv
    rows = []
    for low, high in [(.4,.8), (.5,1.), (.65,1.25), (.8,1.5)]:
        groups = np.select([cv <= low, cv <= high], ["X","Y"], "Z")
        rows.append({"x_max":low, "y_max":high,
                     **{key:int((groups==key).sum()) for key in "XYZ"}})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path, help="本地 UCI 主实验结果目录")
    ap.add_argument("--input", type=Path, default=ROOT/"data/raw/online_retail_II.xlsx")
    args = ap.parse_args()
    folder = args.folder
    if (ROOT/"examples") in folder.resolve().parents:
        ap.error("请选择本地新批次，保留仓库示例。")
    meta = json.loads((folder/"run.json").read_text(encoding="utf-8"))
    cfg = meta["config"]
    if (meta["source"] != "uci" or meta["backend"] != "scipy" or
            meta["source_sha256"] != digest(args.input) or
            cfg != json.loads((ROOT/"config/base.json").read_text(encoding="utf-8")) or
            meta.get("forecast_models") != ["MA28","SES","Croston","SBA"] or
            "S1" not in meta["scenes"] or .75 not in meta["budgets"]):
        ap.error("请使用同一工作簿与默认参数执行 UCI 主实验，包含 S1 及 75% 预算。")
    runs = pd.read_csv(folder/"runs.csv")
    ref = runs.query("scenario=='S1' and budget_ratio==0.75 and policy=='P3'").sort_values("seed")
    sales, _ = load_sales("uci", args.input, cfg)
    results = analyse(sales, cfg, meta["repeats"])
    control = results[results.variant=="base"]
    if (not np.array_equal(control.seed, ref.seed) or
            not np.allclose(control.cost, ref.total_cost, rtol=0, atol=.01) or
            not np.allclose(control.fill, ref.fill, rtol=0, atol=1e-6)):
        raise ValueError("基线与主实验不一致，请核对版本及求解器。")
    xyz = xyz_counts(pd.read_csv(folder/"products.csv"))
    for key, frame in [("sensitivity", results), ("xyz", xyz)]:
        frame.to_csv(folder/(key+".csv"), index=False, encoding="utf-8-sig", float_format="%.8f")


if __name__ == "__main__":
    main()
