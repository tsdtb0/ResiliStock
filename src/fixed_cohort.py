"""在相同的商品编码上复验 S1、S4，保留两期独立训练与定价。"""
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import digest, load_sales
from .download import NAME, RAW, SHA256
from .experiment import ROOT, compute_from_sales
from .window_study import PUBLISHED, RATIO, SCENES, compare_windows, prior_config


def training_pool(sales, cfg):
    rows = sales.loc[(sales.date >= cfg["start"]) & (sales.date < cfg["validation"])]
    return rows.groupby("sku").agg(active=("date", "nunique"), revenue=("revenue", "sum")).sort_values(
        ["revenue", "sku"], ascending=[False, True])


def select_cohort(sales, early, late):
    """先复原早期 30 种商品，再检查它们能否在后期训练集独立估价。"""
    a, b = (training_pool(sales, cfg) for cfg in (early, late))
    pool = a[a.active >= early["min_active_days"]]
    n = early["n_sku"]
    if len(pool) < n:
        raise ValueError("早期训练期的合格商品不足")

    def sample(frame):
        return frame.index[np.linspace(0, len(frame) - 1, n, dtype=int)]

    original = sample(pool)
    status = pool[["active"]].rename(columns={"active": "early_days"}).copy()
    status["early_rank"] = np.arange(1, len(pool) + 1)
    status["late_days"] = b.active.reindex(pool.index, fill_value=0)
    status["original"] = status.index.isin(original)
    status["eligible"] = status.late_days >= late["min_active_days"]
    retained = status[status.eligible]
    if len(retained) < n:
        raise ValueError("两期训练均达标的商品不足，不填补价格或扩大范围")
    intact = status.loc[original, "eligible"].all()
    selected = original if intact else sample(retained)
    status["selected"] = status.index.isin(selected)
    counts = {"early_pool": len(pool), "late_pool": int((b.active >= late["min_active_days"]).sum()),
              "common_pool": len(retained), "rule": "original" if intact else "retrospective"}
    return status.loc[status.original | status.selected].reset_index(), counts


def window_sales(sales, cfg, members):
    mask = sales.date.between(cfg["start"], cfg["end"]) & sales.sku.isin(members)
    return sales.loc[mask].copy()


def replay(sales, cfg, members, path, out, reps, backend):
    data = window_sales(sales, cfg, members)
    sample = pd.DataFrame([dict(kept_rows=len(data), n_sku=data.sku.nunique())])
    out.mkdir()
    meta = compute_from_sales(out, cfg, "uci", path, [RATIO], list(SCENES), reps,
                              backend, 1, data, sample)
    products = pd.read_csv(out / "products.csv", dtype={"sku": str})
    if set(products.sku) != set(members):
        raise ValueError("固定商品组与实际选品不符")
    models = pd.read_csv(out / "forecasts.csv", dtype={"sku": str})
    choices = models.loc[models.chosen, ["sku", "model"]]
    products = products.merge(choices, on="sku", validate="one_to_one")
    return meta, products


def selection_changes(runs, seeds):
    """在各年度内比较选品规则，复用同一套种子配对和自助抽样。"""
    periods = (("early", ROOT / "examples/prior_year"), ("late", PUBLISHED))
    parts = []
    for frame, (window, folder) in zip(runs, periods, strict=True):
        reference = pd.read_csv(folder / "runs.csv")
        stats = compare_windows(frame, reference, seeds)
        contrasts = stats[stats.comparison.isin(["P2-P1", "P3-P1"])]
        parts.append(contrasts.assign(window=window))
    return pd.concat(parts, ignore_index=True).rename(
        columns=lambda s: s.replace("prior", "fixed").replace("published", "independent"))


def run_study(sales, path, out, ref, reps):
    late = ref["config"]
    early = prior_config(late)
    cohort, counts = select_cohort(sales, early, late)
    members = cohort.loc[cohort.selected, "sku"].tolist()
    out.mkdir(parents=True)
    cohort.to_csv(out / "cohort.csv", index=False)
    batches, products, runs, audits = {}, [], [], []
    for label, cfg in (("early", early), ("late", late)):
        folder = out / label
        info, items = replay(sales, cfg, members, path, folder, reps, ref["backend"])
        batches[label] = info
        products.append(items.assign(window=label))
        runs.append(pd.read_csv(folder / "runs.csv").assign(window=label))
        audits.append(pd.read_csv(folder / "audit.csv").assign(window=label))
    for name, parts in (("products", products), ("runs", runs), ("audit", audits)):
        pd.concat(parts, ignore_index=True).to_csv(out / f"{name}.csv", index=False,
                                                  float_format="%.8f")
    seeds = range(late["seed"], late["seed"] + reps)
    stats = compare_windows(*runs, seeds)
    stats = stats.rename(columns=lambda s: s.replace("prior", "early").replace("published", "late"))
    stats.to_csv(out / "comparison.csv", index=False, float_format="%.8f")
    selection_changes(runs, seeds).to_csv(out / "selection_changes.csv", index=False,
                                         float_format="%.8f")
    (out / "study.json").write_text(json.dumps(dict(selection=counts, windows=batches),
                                              ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW / NAME)
    parser.add_argument("--output", type=Path, default=ROOT / "results/fixed_cohort")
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
    late = ref["config"]
    sales, _ = load_sales("uci", args.input, dict(late, start=prior_config(late)["start"]))
    run_study(sales, args.input, out, ref, args.reps)
    print("配对结果已保存至", out)


if __name__ == "__main__":
    main()
