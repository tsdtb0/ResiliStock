"""冻结早期商品名单，比较两档 A 类服务影子价格与已发布的三种策略。"""
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd
import scipy

from .data import digest, load_sales, prepare_frozen_cohort
from .download import RAW, NAME, SHA256
from .experiment import ROOT
from .forecast import validate
from .frozen_cohort import EARLY
from .planning import market
from .simulation import simulate
from .window_study import METRICS, POLICIES, RATIO, SCENES, aligned, prior_config

LATE = ROOT / "examples/frozen_cohort"
PRICES = (.50, 2.00)
TARGET = .90


def paired(new, reference, seeds):
    """同一窗口、场景、种子配对。区间只反映交期及规划抽样波动。"""
    reference = aligned(reference, seeds)
    keys = ["scenario", "seed"]
    index = pd.MultiIndex.from_product([SCENES, seeds], names=keys)
    if (len(new) != len(index) or not new.policy.eq("P3").all()
            or not new.budget_ratio.eq(RATIO).all()):
        raise ValueError("保护组的数量、策略或预算错误")
    actual = new.set_index(keys, verify_integrity=True).reindex(index)
    if not np.isfinite(actual[list(METRICS)].to_numpy()).all():
        raise ValueError("保护组种子或指标不完整")
    draws = np.random.default_rng(20261231).integers(len(seeds), size=(10000, len(seeds)))
    rows = []
    for policy in POLICIES:
        base = reference.xs(policy, level="policy").reindex(index)
        if not actual.demand.eq(base.demand).all():
            raise ValueError("保护组需求与原回放不一致")
        for scene in SCENES:
            for metric in METRICS:
                scale = 1 if metric == "total_cost" else 100
                a = actual.loc[scene, metric].to_numpy() * scale
                b = base.loc[scene, metric].to_numpy() * scale
                diff = a - b
                low, high = np.quantile(diff[draws].mean(axis=1), [.025, .975])
                rows.append(dict(scenario=scene, baseline=policy, metric=metric,
                                 n_pairs=len(diff), protected=a.mean(), original=b.mean(),
                                 delta=diff.mean(), low=low, high=high))
    return pd.DataFrame(rows)


def audit_batch(daily, sku, controls, new, traces):
    """沿用原六项 SQL。原 P1/P2 汇总与新 P3 配成三元组，明细仅取首种子。"""
    tables = {"sales": daily, "products": sku.reset_index(),
              "runs": pd.concat([controls, new], ignore_index=True)}
    for name in ("orders", "inventory", "weeks", "candidates"):
        tables[name] = pd.DataFrame(row for log in traces for row in log[name])
    with closing(sqlite3.connect(":memory:")) as db:
        for name, frame in tables.items():
            frame.to_sql(name, db, index=False)
        db.executescript((ROOT / "sql/indexes.sql").read_text(encoding="utf-8"))
        checks = pd.read_sql_query((ROOT / "sql/audit.sql").read_text(encoding="utf-8"), db)
    if len(checks) != 6 or not checks.errors.eq(0).all():
        raise RuntimeError(checks.to_string())
    return checks


def run_window(sales, roster, cfg, folder, seeds):
    reference = pd.read_csv(folder / "runs.csv")
    baseline = aligned(reference, seeds)
    days, val, test, sku, y, daily = prepare_frozen_cohort(sales, cfg, roster)
    winners, _ = validate(y, val, test, sku, extended=True)
    m = market(sku, cfg)
    data = days, test, y, m, winners
    # 归档仅有汇总。每个窗口只为 SQL 补建首种子的 P1/P2 流水，并核对归档。
    logs = []
    for scene in SCENES:
        for policy in ("P1", "P2"):
            result, log = simulate(policy, scene, RATIO, seeds[0], data, cfg, "scipy", True)
            original = baseline.loc[(scene, policy, seeds[0])]
            for key in (*METRICS, "filled", "demand", "spend", "end_stock"):
                if not np.isclose(result[key], original[key], rtol=0, atol=1e-8):
                    raise ValueError(f"首种子复核失败 {scene} {policy} {key}")
            logs.append(log)
    controls = baseline.reset_index()
    controls = controls[controls.policy != "P3"]
    limits = pd.DataFrame(logs[0]["weeks"] + logs[2]["weeks"])
    limits = limits[["scenario", "budget", "cap_a", "cap_b", "cap_c"]].drop_duplicates()
    yield "limits", limits
    for price in PRICES:
        protected = dict(cfg, service_target=TARGET, a_service_penalty=price)
        records, traces = [], logs.copy()
        for seed in seeds:
            for scene in SCENES:
                row, log = simulate("P3", scene, RATIO, seed, data, protected, "scipy",
                                    trace=seed == seeds[0])
                records.append(row)
                if seed == seeds[0]:
                    traces.append(log)
        new = pd.DataFrame(records)
        # 统计复算使用与归档相同的 8 位小数，SQL 对账仍用未舍入的回放。
        comparison = paired(new.round(8), reference, seeds)
        checks = audit_batch(daily, sku, controls, new, traces)
        for name, frame in (("runs", new), ("comparison", comparison), ("audit", checks)):
            yield name, frame.assign(a_service_penalty=price)
        print(f"{folder.name} / £{price:.2f} / {len(new)} 次 P3 / 六项审计通过", flush=True)


def run_study(sales, out, reps):
    info = [json.loads((p / "run.json").read_text(encoding="utf-8")) for p in (LATE, EARLY)]
    cfg = info[0]["config"]
    if (info[1]["config"] != prior_config(cfg)
            or any(item["source_sha256"] != SHA256 or item["backend"] != "scipy"
                   or item["repeats"] < reps for item in info)
            or cfg.get("service_penalty", 0) or cfg.get("a_service_penalty", 0)):
        raise ValueError("两期原始批次配置不一致或已含服务惩罚")
    seeds = range(cfg["seed"], cfg["seed"] + reps)
    roster = pd.read_csv(EARLY / "products.csv", dtype={"sku": str},
                         usecols=["sku", "reference_price"])
    out.mkdir(parents=True)
    frames = {name: [] for name in ("runs", "comparison", "audit", "limits")}
    for label, folder, meta in zip(("late", "early"), (LATE, EARLY), info, strict=True):
        for name, frame in run_window(sales, roster, meta["config"], folder, seeds):
            frames[name].append(frame.assign(window=label))
    for name, parts in frames.items():
        pd.concat(parts, ignore_index=True).to_csv(out / f"{name}.csv", index=False,
                                                  float_format="%.8f")
    study = dict(source_sha256=SHA256, roster="examples/prior_year/products.csv",
                 references={"late": "examples/frozen_cohort", "early": "examples/prior_year"},
                 service_target=TARGET, a_service_penalties=PRICES, service_penalty=0,
                 budget_ratio=RATIO, scenarios=SCENES, seeds=list(seeds), backend="scipy",
                 versions=dict(python=sys.version.split()[0], scipy=scipy.__version__,
                               numpy=np.__version__, pandas=pd.__version__))
    (out / "study.json").write_text(json.dumps(study, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW / NAME)
    parser.add_argument("--output", type=Path, default=ROOT / "results/a_service")
    parser.add_argument("--reps", type=int, default=30)
    args = parser.parse_args()
    out = args.output.resolve()
    if not 2 <= args.reps <= 30:
        parser.error("重复次数须为 2 至 30")
    if out.exists() or ROOT / "examples" in out.parents:
        parser.error("请使用 examples 以外的新目录")
    if not args.input.is_file() or digest(args.input) != SHA256:
        parser.error("需要校验通过的 UCI 工作簿，请先运行 python -m src.download")
    cfg = json.loads((LATE / "run.json").read_text(encoding="utf-8"))["config"]
    sales, _ = load_sales("uci", args.input, dict(cfg, start=prior_config(cfg)["start"]))
    run_study(sales, out, args.reps)
    print("配对结果已保存至", out)


if __name__ == "__main__":
    main()
