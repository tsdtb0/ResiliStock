"""复验固定 S1/75% 预算下的 ETA 可见性对照。"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from src.data import digest, load_sales, prepare
from src.download import SHA256
from src.forecast import validate
from src.planning import market
from src.simulation import simulate

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--input", type=Path, default=root/"data/raw/online_retail_II.xlsx")
    ap.add_argument("--output", type=Path, default=root/"results/eta_sensitivity")
    ap.add_argument("--reps", type=int, default=30)
    args = ap.parse_args()
    ref_meta = json.loads((root / "examples/uci/run.json").read_text())
    cfg = ref_meta["config"]
    if not 1 <= args.reps <= ref_meta["repeats"]:
        ap.error("请选择 1 至已发布运行的随机种子数。")
    if not args.input.is_file():
        ap.error("缺少工作簿，请先运行 python -m src.download，或用 --input 指定路径。")
    if not digest(args.input) == SHA256 == ref_meta["source_sha256"]:
        ap.error("工作簿与已发布的 UCI 版本不一致。")
    out = args.output.resolve()
    if out.exists() or (root/"examples") in out.parents or out == (root/"examples"):
        ap.error("输出目录必须为新目录，并且不能放在已发布的 examples 中。")
    out.mkdir(parents=True)
    print("工作簿版本校验通过，正在读取交易数据", flush=True)
    sales, _ = load_sales("uci", args.input, cfg)
    days, val, test, sku, y, _ = prepare(sales, cfg)
    winner, _ = validate(y, val, test, sku, True)
    m = market(sku, cfg)
    data = (days, test, y, m, winner)
    print(f"{len(sku)} SKU，{len(days)-test} 个回放日", flush=True)
    rows = []
    for seed in range(cfg["seed"], cfg["seed"] + args.reps):
        for visibility in ("confirmed", "promised"):
            for policy in ("P1", "P2", "P3"):
                stats, _ = simulate(policy, "S1", .75, seed, data,
                                    dict(cfg, eta_visibility=visibility), "scipy")
                rows.append(dict(visibility=visibility, **stats))
        if (seed - cfg["seed"] + 1) % 5 == 0:
            print("已完成种子数", seed-cfg["seed"]+1, flush=True)
    runs = pd.DataFrame(rows)
    key = ["policy", "seed"]
    metrics = ["total_cost", "fill", "fill_a", "avg_inventory", "spend", "end_stock", "end_inbound"]
    a = runs[runs.visibility == "confirmed"].set_index(key).sort_index()
    b = runs[runs.visibility == "promised"].set_index(key).sort_index()
    if not a.index.is_unique or not a.index.equals(b.index) or not np.array_equal(a.demand, b.demand):
        raise ValueError("两组回放的策略、种子或需求无法逐一匹配。")
    ref = pd.read_csv(root/"examples/uci/runs.csv").query("scenario=='S1' and budget_ratio==0.75")
    ref = ref.set_index(key).loc[a.index]
    checks = {k:float(np.max(np.abs(a[k]-ref[k]))) for k in metrics}
    print("Published confirmed maximum absolute differences", checks, flush=True)
    tolerance = {"total_cost": .01, "fill": 1e-6, "fill_a": 1e-6, "avg_inventory": .01,
                 "spend": .01, "end_stock": 0, "end_inbound": 0}
    if not all(checks[k] <= tol for k, tol in tolerance.items()):
        raise ValueError("confirmed 回放与发布基准不符，请检查依赖和模型版本。")
    diff = b[metrics] - a[metrics]
    runs.to_csv(out/"runs.csv", index=False)
    diff.to_csv(out/"paired_differences.csv")
    rng = np.random.default_rng(20261231)
    summaries = []
    for policy in ("P1", "P2", "P3"):
        aa, bb, dd = a.loc[policy], b.loc[policy], diff.loc[policy]
        inds = rng.integers(0,len(dd),(10000,len(dd)))
        for metric in metrics:
            z = dd[metric].to_numpy()
            lo, hi = np.quantile(z[inds].mean(axis=1), [.025,.975])
            unit = "GBP" if metric in ("total_cost","avg_inventory","spend") else ("percentage_points" if metric in ("fill","fill_a") else "units")
            scale = 100 if unit == "percentage_points" else 1
            summaries.append(dict(policy=policy, metric=metric, n_pairs=len(dd), unit=unit,
                                  confirmed_mean=scale*aa[metric].mean(), promised_mean=scale*bb[metric].mean(),
                                  mean_delta=scale*z.mean(), median_delta=scale*np.median(z),
                                  p10_delta=scale*np.quantile(z,.1), p90_delta=scale*np.quantile(z,.9),
                                  ci95_low=scale*lo,ci95_high=scale*hi))
    summary = pd.DataFrame(summaries)
    summary.to_csv(out/"summary.csv",index=False)
    meta = dict(source_sha256=SHA256, config=cfg, scenario="S1", budget_ratio=.75,
                seeds=list(range(cfg["seed"],cfg["seed"]+args.reps)),
                packages=dict(scipy=scipy.__version__, numpy=np.__version__, pandas=pd.__version__),
                published_baseline_max_abs_diff=checks,
                bootstrap=dict(seed=20261231, reps=10000, unit="paired simulation seed",
                               scope="fixed observed demand path, variation of delivery and planning draws only"))
    (out/"study.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.query("policy=='P3'").to_string(index=False), flush=True)
    print("已保存至", out, flush=True)


if __name__ == "__main__":
    main()
