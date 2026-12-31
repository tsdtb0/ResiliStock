"""冻结早期 30 个 SKU，只回放后期，不按后期活跃度换样。"""
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import json
from pathlib import Path

import pandas as pd

from .data import digest, load_sales
from .download import NAME, RAW, SHA256
from .experiment import ROOT, compute_from_sales
from .window_study import PUBLISHED, RATIO, SCENES, compare_windows, prior_config

EARLY = ROOT / "examples/prior_year"
CONTRASTS = (("P3", "P2"), ("P3", "P1"))


def status_summary(runs, cohort):
    """同一情景需求固定，缺货量按配对种子取均值。无需求时满足率留空。"""
    counts = cohort.training_status.value_counts()
    demand = runs[["demand_" + k for k in counts.index]].sum(axis=1)
    lost = runs[["lost_" + k for k in counts.index]].sum(axis=1)
    if not (demand.eq(runs.demand) & lost.eq(runs.demand - runs.filled)).all():
        raise ValueError("分组需求或缺货无法与回放总量核对")
    records = []
    for (scenario, policy), frame in runs.groupby(["scenario", "policy"]):
        for key, count in counts.items():
            qty = frame["demand_" + key].unique().item()
            missing = frame["lost_" + key].mean()
            records.append(dict(scenario=scenario, policy=policy, training_status=key,
                                skus=count, seeds=len(frame), demand=qty, mean_lost=missing,
                                fill=1 - missing / qty if qty else None))
    return pd.DataFrame(records)


def run_study(sales, cleaning, path, out, ref, reps):
    cfg = ref["config"]
    early = json.loads((EARLY / "run.json").read_text(encoding="utf-8"))
    if (early["config"] != prior_config(cfg) or early["source_sha256"] != ref["source_sha256"]
            or early["backend"] != ref["backend"]):
        raise ValueError("早期批次与后期研究配置不匹配")
    frozen = pd.read_csv(EARLY / "products.csv", dtype={"sku": str},
                         usecols=["sku", "reference_price"])
    prior = pd.read_csv(EARLY / "runs.csv")
    seeds = range(cfg["seed"], cfg["seed"] + reps)
    out.mkdir(parents=True)
    info = compute_from_sales(out, cfg, "uci", path, [RATIO], list(SCENES), reps,
                              ref["backend"], 1, sales, cleaning, frozen=frozen)
    runs = pd.read_csv(out / "runs.csv")
    stats = compare_windows(prior, runs, seeds, contrasts=CONTRASTS)
    stats = stats.rename(columns=lambda s: s.replace("prior", "early").replace("published", "late"))
    products = pd.read_csv(out / "products.csv", dtype={"sku": str})
    scores = pd.read_csv(out / "forecasts.csv", dtype={"sku": str})
    chosen = scores.loc[scores.chosen, ["sku", "model", "validation_units"]]
    cohort = products.merge(chosen, on="sku", validate="one_to_one")
    if set(cohort.sku) != set(frozen.sku) or len(runs) != 6 * reps:
        raise ValueError("实际商品或回放数量不符")
    status = status_summary(runs, cohort)
    for name, frame in (("cohort", cohort), ("comparison", stats), ("status", status)):
        frame.to_csv(out / f"{name}.csv", index=False, float_format="%.8f")
    info["frozen_cohort"] = dict(roster="examples/prior_year/products.csv",
                                 paired_runs="examples/prior_year/runs.csv",
                                 early_config=early["config"],
                                 counts=cohort.training_status.value_counts().to_dict())
    (out / "run.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW / NAME)
    parser.add_argument("--output", type=Path, default=ROOT / "results/frozen_cohort")
    parser.add_argument("--reps", type=int, default=30)
    args = parser.parse_args()
    ref = json.loads((PUBLISHED / "run.json").read_text(encoding="utf-8"))
    if not 2 <= args.reps <= ref["repeats"]:
        parser.error("重复次数须在 2 和原回测种子数量之间")
    out = args.output.resolve()
    if out.exists() or ROOT / "examples" in out.parents:
        parser.error("请使用 examples 以外的新目录")
    if not args.input.is_file():
        parser.error("缺少 UCI 工作簿，请先运行 python -m src.download")
    if not digest(args.input) == SHA256 == ref["source_sha256"]:
        parser.error("工作簿与原研究版本不符")
    sales, cleaning = load_sales("uci", args.input, ref["config"])
    run_study(sales, cleaning, args.input, out, ref, args.reps)
    print("冻结名单的配对结果已保存至", out)


if __name__ == "__main__":
    main()
