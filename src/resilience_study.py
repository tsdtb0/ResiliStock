"""复验销量截断、库存修正与 A 类优先采购，S0 为逐种子正常供货对照。"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import scipy

from .a_service import EARLY, LATE, audit_batch
from .data import digest, load_sales, prepare_frozen_cohort
from .download import NAME, RAW, SHA256
from .experiment import ROOT
from .forecast import validate
from .planning import market
from .simulation import simulate

SCENES = ("S0", "S1", "S4")
PANELS = ("frozen", "sample_1", "sample_2", "spring", "budget_50", "budget_100", "supply")
ARMS = {
    "fixed": ("P1", "requests"),
    "sold_2": ("P2", "fulfilled_only"), "sold_3": ("P3", "fulfilled_only"),
    "adjust_2": ("P2", "stockout_adjusted"), "adjust_3": ("P3", "stockout_adjusted"),
    "priority": ("P3", "stockout_adjusted"),
    "full_2": ("P2", "requests"), "full_3": ("P3", "requests"),
}


def arms(panel):
    return [a for a in ARMS if panel == "frozen" or not a.startswith("full")]


def settings(base, panel):
    cfg = dict(base)
    ratio = {"budget_50": .5, "budget_100": 1.}.get(panel, .75)
    if panel == "spring":
        cfg.update(start="2010-08-01", validation="2011-02-01", test="2011-04-01", end="2011-07-31")
    if panel == "supply":
        s = base["suppliers"]
        cfg["suppliers"] = dict(s, B=dict(s["B"], lead=10, on_time=.85, factor=1.20))
    return cfg, ratio


def rosters(sales, ref, original):
    """按早期训练销售额分 30 层，每层取约 1/3、2/3 位置。后期资料不参与。"""
    early = ref["frozen_cohort"]["early_config"]
    train = sales[(sales.date >= early["start"]) & (sales.date < early["validation"])]
    pool = train.groupby("sku").agg(active=("date", "nunique"), units=("qty", "sum"),
                                    revenue=("revenue", "sum"))
    pool = pool[(pool.active >= early["min_active_days"]) & ~pool.index.isin(original.sku)]
    pool = pool.sort_values(["revenue", "sku"], ascending=[False, True])
    pool["reference_price"] = (pool.revenue / pool.units).round(4)
    n = early["n_sku"]
    if len(pool) < 3 * n:
        raise ValueError("早期训练商品不足以分层抽样")
    groups = {"frozen": original}
    for j in (1, 2):
        idx = ((np.arange(n) + j / 3) * len(pool) / n).astype(int)
        groups[f"sample_{j}"] = pool.iloc[idx][["reference_price"]].reset_index()
    return groups


def replay(job):
    panel, seed, cfg, ratio, data = job
    rows, traces = [], {}
    for arm in arms(panel):
        policy, mode = ARMS[arm]
        options = dict(cfg, demand_visibility=mode, a_priority=arm == "priority")
        for scene in SCENES:
            row, log = simulate(policy, scene, ratio, seed, data, options, "scipy",
                                trace=seed == cfg["seed"])
            rows.append(dict(panel=panel, arm=arm, **row))
            if seed == cfg["seed"]:
                traces[arm, scene] = log
    return rows, traces


def audit_panel(daily, sku, runs, traces):
    for arm in runs.arm.unique():
        if ARMS[arm][0] != "P3":
            continue
        p2 = "adjust_2" if arm == "priority" else arm[:-1] + "2"
        controls = runs[runs.arm.isin(["fixed", p2])]
        logs = [traces[a, scene] for a in ("fixed", p2, arm) for scene in SCENES]
        checks = audit_batch(daily, sku, controls, runs[runs.arm == arm], logs)
        yield checks.assign(panel=runs.panel.iloc[0], arm=arm)


def study(sales, ref, reps, workers):
    original = pd.read_csv(EARLY / "products.csv", dtype={"sku": str}, usecols=["sku", "reference_price"])
    groups = rosters(sales, ref, original)
    base = ref["config"]
    seeds = list(range(base["seed"], base["seed"] + reps))
    records, audits = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for panel in PANELS:
            cfg, ratio = settings(base, panel)
            roster = groups.get(panel, original)
            days, val, test, sku, y, daily = prepare_frozen_cohort(sales, cfg, roster)
            winners, _ = validate(y, val, test, sku, extended=True)
            data = days, test, y, market(sku, cfg), winners
            jobs = [(panel, seed, cfg, ratio, data) for seed in seeds]
            rows, details = [], {}
            for i, (batch, logs) in enumerate(pool.map(replay, jobs)):
                rows.extend(batch)
                details.update(logs)
                if (i + 1) % 5 == 0 or i + 1 == reps:
                    print(panel, i + 1, "/", reps, flush=True)
            frame = pd.DataFrame(rows)
            audits.extend(audit_panel(daily, sku, frame, details))
            records.append(frame)
    meta = dict(study="resilience", source_sha256=SHA256, seeds=seeds, scenes=SCENES,
                panels={p: settings(base, p) for p in PANELS}, arms=ARMS,
                service_target=.9, backend="scipy", bootstrap=dict(seed=20261231, reps=10000),
                versions=dict(python=sys.version.split()[0], scipy=scipy.__version__,
                              numpy=np.__version__, pandas=pd.__version__))
    return dict(runs=pd.concat(records, ignore_index=True), audit=pd.concat(audits, ignore_index=True),
                rosters=pd.concat([r.assign(roster=k) for k, r in groups.items()], ignore_index=True)), meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW / NAME)
    parser.add_argument("--output", type=Path, default=ROOT / "results/resilience")
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    out = args.output.resolve()
    if not 2 <= args.reps <= 30 or not 1 <= args.workers <= 30:
        parser.error("重复次数为 2 至 30，进程数为 1 至 30")
    if out.exists() or ROOT / "examples" in out.parents:
        parser.error("请选择 examples 外的新目录")
    ref = json.loads((LATE / "run.json").read_text(encoding="utf-8"))
    if not args.input.is_file() or not digest(args.input) == SHA256 == ref["source_sha256"]:
        parser.error("需要原版 UCI 工作簿，请先运行 python -m src.download")
    cfg = dict(ref["config"], start=ref["frozen_cohort"]["early_config"]["start"])
    sales, _ = load_sales("uci", args.input, cfg)
    frames, meta = study(sales, ref, args.reps, args.workers)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "batch"
        stage.mkdir()
        for name, frame in frames.items():
            frame.to_csv(stage / f"{name}.csv", index=False, float_format="%.8f")
        (stage / "study.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        from .resilience_report import process
        process(stage, write=True)
        stage.rename(out)
    print("已保存", out)


if __name__ == "__main__":
    main()
