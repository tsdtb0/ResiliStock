"""用首个完整年度回放 S1、S4，与已发布年度的相同种子配对。"""
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import digest
from .download import NAME, RAW, SHA256
from .experiment import ROOT, compute
from .publish import publish

PUBLISHED = ROOT / "examples/uci"
SCENES = ("S1", "S4")
POLICIES = ("P1", "P2", "P3")
RATIO = .75
METRICS = ("total_cost", "fill", "fill_a")


def prior_config(config):
    """只平移日历边界。商品、参考价与预算金额由早期训练数据重新估计。"""
    dates = {key: (pd.Timestamp(config[key]) - pd.DateOffset(years=1)).date().isoformat()
             for key in ("start", "validation", "test", "end")}
    if dates["end"] >= config["start"]:
        raise ValueError("两个研究窗口不能重叠")
    return {**config, **dates}


def aligned(frame, seeds):
    index = pd.MultiIndex.from_product([SCENES, POLICIES, seeds],
                                       names=["scenario", "policy", "seed"])
    rows = frame.loc[frame.budget_ratio.eq(RATIO) & frame.scenario.isin(SCENES)
                     & frame.seed.isin(seeds)]
    selected = rows.set_index(index.names, verify_integrity=True).reindex(index)
    if not np.isfinite(selected[[*METRICS, "demand"]].to_numpy()).all():
        raise ValueError("缺少配对记录或指标")
    if selected.groupby(level=["scenario", "seed"]).demand.nunique().ne(1).any():
        raise ValueError("同一窗口内的三种策略必须面对相同需求")
    return selected


def compare_windows(earlier, published, seeds, *, contrasts=(("P2", "P1"), ("P3", "P1"))):
    """同一次抽样保留两年、两种情景和全部策略的配对关系。"""
    seeds = list(seeds)
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        raise ValueError("至少需要两个不同的配对种子")
    early, late = (aligned(frame, seeds) for frame in (earlier, published))
    draws = np.random.default_rng(20261231).integers(len(seeds), size=(10000, len(seeds)))
    records = []
    for scene in SCENES:
        for metric in METRICS:
            scale = 1 if metric == "total_cost" else 100
            series = {}
            for policy in POLICIES:
                series[policy] = np.stack([f.loc[(scene, policy), metric].to_numpy()
                                           for f in (early, late)]) * scale
            for left, right in contrasts:
                series[f"{left}-{right}"] = series[left] - series[right]
            for label, (a, b) in series.items():
                row = dict(scenario=scene, comparison=label, metric=metric, n_pairs=len(seeds))
                for name, values in (("prior", a), ("published", b), ("prior_minus_published", a - b)):
                    lo, hi = np.quantile(values[draws].mean(axis=1), [.025, .975])
                    row[name] = values.mean()
                    row[name + "_low"] = lo
                    row[name + "_high"] = hi
                records.append(row)
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW / NAME)
    parser.add_argument("--output", type=Path, default=ROOT / "results/prior_year")
    parser.add_argument("--reps", type=int, default=30)
    args = parser.parse_args()
    ref = json.loads((PUBLISHED / "run.json").read_text(encoding="utf-8"))
    if not 2 <= args.reps <= ref["repeats"]:
        parser.error("重复次数须介于 2 和已发布的配对种子数之间")
    out = args.output.resolve()
    if out.exists() or ROOT / "examples" in out.parents:
        parser.error("请使用 examples 以外的新目录")
    if not args.input.is_file():
        parser.error("缺少 UCI 工作簿，请先运行 python -m src.download")
    if not digest(args.input) == SHA256 == ref["source_sha256"]:
        parser.error("工作簿与原研究版本不符")
    cfg = prior_config(ref["config"])
    seeds = range(cfg["seed"], cfg["seed"] + args.reps)
    reference = pd.read_csv(PUBLISHED / "runs.csv")
    out.mkdir(parents=True)
    compute(out, cfg, "uci", args.input, [RATIO], list(SCENES), args.reps, ref["backend"], 1)
    stats = compare_windows(pd.read_csv(out / "runs.csv"), reference, seeds)
    stats.to_csv(out / "comparison.csv", index=False, float_format="%.8f")
    publish(out)
    print(stats.loc[stats.comparison == "P3-P1"].to_string(index=False))


if __name__ == "__main__":
    main()
