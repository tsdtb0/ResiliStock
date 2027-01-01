"""复验只看已售件数时的补货反馈。复用冻结名单后期的完整请求回放。"""
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import scipy

from .a_service import LATE, audit_batch
from .data import digest, load_sales, prepare_frozen_cohort
from .download import NAME, RAW, SHA256
from .experiment import ROOT
from .forecast import validate
from .frozen_cohort import EARLY
from .planning import market
from .simulation import simulate
from .window_study import METRICS, POLICIES, RATIO, SCENES, aligned

DYNAMIC = ("P2", "P3")


def paired(runs, reference, seeds):
    """在同一策略、冲击和种子内，以仅已售模式减完整请求模式。"""
    keys = ["scenario", "policy", "seed"]
    index = pd.MultiIndex.from_product([SCENES, DYNAMIC, seeds], names=keys)
    original = aligned(reference, seeds).loc[index]
    if (len(runs) != len(index) or not runs.budget_ratio.eq(RATIO).all()
            or not runs.demand_visibility.eq("fulfilled_only").all()):
        raise ValueError("观测模式、预算或回放数量不符")
    current = runs.set_index(keys, verify_integrity=True).reindex(index)
    if not current.demand.eq(original.demand).all():
        raise ValueError("配对不完整或外部请求总量不一致")
    draws = np.random.default_rng(20261231).integers(len(seeds), size=(10000, len(seeds)))
    rows = []
    for scene in SCENES:
        for policy in DYNAMIC:
            for metric in (*METRICS, "spend", "lost_margin", "avg_inventory"):
                scale = 100 if metric in ("fill", "fill_a") else 1
                a, b = [f.loc[(scene, policy), metric].to_numpy() * scale
                        for f in (original, current)]
                diff = b - a
                if not np.isfinite(diff).all():
                    raise ValueError(f"缺少有效指标 {metric}")
                low, high = np.quantile(diff[draws].mean(axis=1), [.025, .975])
                rows.append(dict(scenario=scene, policy=policy, metric=metric, n_pairs=len(seeds),
                                 requests=a.mean(), fulfilled_only=b.mean(), delta=diff.mean(),
                                 low=low, high=high))
    return pd.DataFrame(rows)


def run_study(sales, out, ref, reps):
    cfg = ref["config"]
    if (ref["backend"] != "scipy" or cfg.get("demand_visibility", "requests") != "requests"
            or ref["source_sha256"] != SHA256 or ref["repeats"] < reps):
        raise ValueError("原回放的版本、模式或种子数量不符")
    seeds = range(cfg["seed"], cfg["seed"] + reps)
    reference = pd.read_csv(LATE / "runs.csv")
    baseline = aligned(reference, seeds)
    roster = pd.read_csv(EARLY / "products.csv", dtype={"sku": str},
                         usecols=["sku", "reference_price"])
    days, val, test, sku, y, daily = prepare_frozen_cohort(sales, cfg, roster)
    winners, scores = validate(y, val, test, sku, extended=True)
    models = scores.loc[scores.chosen].set_index("sku").model
    published = pd.read_csv(LATE / "cohort.csv", dtype={"sku": str}).set_index("sku")
    if not models.reindex(sku.index).equals(published.model.reindex(sku.index)):
        raise ValueError("验证期选型与原冻结组不符")
    data = days, test, y, market(sku, cfg), winners
    pos = dict(cfg, demand_visibility="fulfilled_only")
    traces = []
    # 首种子核对原三策略，再重建 P1 明细供 SQL 核账。其余种子沿用归档 P1。
    for scene in SCENES:
        for policy in POLICIES:
            expected = baseline.loc[(scene, policy, seeds[0])]
            for mode in ([cfg, pos] if policy == "P1" else [cfg]):
                row, log = simulate(policy, scene, RATIO, seeds[0], data, mode, "scipy",
                                    trace=policy == "P1" and mode is pos)
                for key in (*METRICS, "spend", "demand", "filled", "end_stock", "end_inbound"):
                    if not np.isclose(row[key], expected[key], rtol=0, atol=1e-8):
                        raise ValueError(f"首种子基准不符 {scene} {policy} {key}")
                if mode is pos:
                    traces.append(log)
    print("原三策略和仅看已售的 P1 首种子核对通过", flush=True)
    records = []
    for seed in seeds:
        for scene in SCENES:
            for policy in DYNAMIC:
                row, log = simulate(policy, scene, RATIO, seed, data, pos, "scipy",
                                    trace=seed == seeds[0])
                records.append(row)
                if seed == seeds[0]:
                    traces.append(log)
        if len(records) % 20 == 0:
            print(f"已完成 {len(records)}/{4 * reps} 条配对回放", flush=True)
    runs = pd.DataFrame(records).assign(demand_visibility="fulfilled_only")
    controls = baseline.xs("P1", level="policy", drop_level=False).reset_index()
    audit = audit_batch(daily, sku, controls, runs, traces)
    comparison = paired(runs.round(8), reference, seeds)
    out.mkdir(parents=True)
    for name, frame in (("runs", runs), ("audit", audit), ("comparison", comparison)):
        frame.to_csv(out / f"{name}.csv", index=False, float_format="%.8f")
    study = dict(source_sha256=SHA256, reference="examples/frozen_cohort", config=pos,
                 scenarios=SCENES, budget_ratio=RATIO, seeds=list(seeds), policies=DYNAMIC,
                 detail_seed=seeds[0], backend="scipy", versions=dict(python=sys.version.split()[0],
                 scipy=scipy.__version__, numpy=np.__version__, pandas=pd.__version__))
    (out / "study.json").write_text(json.dumps(study, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW / NAME)
    parser.add_argument("--output", type=Path, default=ROOT / "results/demand_visibility")
    parser.add_argument("--reps", type=int, default=30)
    args = parser.parse_args()
    out = args.output.resolve()
    if not 2 <= args.reps <= 30:
        parser.error("重复次数须为 2 至 30")
    if out.exists() or ROOT / "examples" in out.parents:
        parser.error("请使用 examples 以外的新目录")
    if not args.input.is_file() or digest(args.input) != SHA256:
        parser.error("需要校验通过的 UCI 工作簿，请先运行 python -m src.download")
    ref = json.loads((LATE / "run.json").read_text(encoding="utf-8"))
    sales, _ = load_sales("uci", args.input, ref["config"])
    run_study(sales, out, ref, args.reps)
    print("需求观测对照已保存至", out)


if __name__ == "__main__":
    main()
