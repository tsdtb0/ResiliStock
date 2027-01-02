"""配对实验与汇总。所有路径只在本次输出目录写文件。"""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
import numpy as np
import pandas as pd
import scipy
from .data import load_sales, prepare, prepare_frozen_cohort, digest
from .forecast import validate
from .metrics import inventory_health, supplier_performance
from .planning import market
from .simulation import simulate, RULES, SCENES

ROOT = Path(__file__).resolve().parents[1]
GROUP = ["budget_ratio", "scenario", "policy"]
KEY = ["budget_ratio", "scenario", "seed"]


def paired_summary(runs):
    baseline = runs[runs.policy == "P1"][KEY + ["total_cost", "fill"]].rename(
        columns={"total_cost": "p1_cost", "fill": "p1_fill"})
    pairs = runs.merge(baseline, on=KEY, validate="many_to_one")
    pairs["delta_cost"] = pairs.total_cost - pairs.p1_cost
    pairs["delta_fill_pp"] = (pairs.fill - pairs.p1_fill) * 100
    pairs["both_better"] = (pairs.delta_cost < 0) & (pairs.delta_fill_pp >= 0)
    g = pairs.groupby(GROUP, sort=True)
    summary = g.agg(n=("seed", "size"), total_cost=("total_cost", "mean"),
                    cost_sd=("total_cost", "std"), cost_p90=("total_cost", lambda x: x.quantile(.9)),
                    fill=("fill", "mean"), fill_p10=("fill", lambda x: x.quantile(.1)),
                    fill_a=("fill_a", "mean"), avg_inventory=("avg_inventory", "mean"),
                    emergency=("emergency", "mean"), holding=("holding", "mean"),
                    lost_margin=("lost_margin", "mean"), premium=("premium", "mean"),
                    spend=("spend", "mean"), stockout_days=("stockout_days", "mean"),
                    ttr=("ttr", "mean"), recovered=("recovery", lambda s: (s == "recovered").sum()),
                    censored=("recovery", lambda s: (s == "censored").sum()),
                    delta_cost=("delta_cost", "mean"), delta_fill_pp=("delta_fill_pp", "mean"),
                    diff_p10=("delta_cost", lambda x:x.quantile(.1)),
                    diff_p90=("delta_cost", lambda x:x.quantile(.9)),
                    both_better=("both_better", "mean")).reset_index()
    if "stable_day" in pairs:
        extra = g.agg(event_fill=("event_fill", "mean"), lost_through_28=("lost_through_28", "mean"),
                      stable_14=("stable_14", "mean"), stable_28=("stable_28", "mean"),
                      stable=("stable_day", "count"), stable_a=("stable_a_day", "count"))
        summary = summary.join(extra, on=GROUP)
    return pairs, summary


def one(job):
    budget, scene, seed, data, cfg, backend, groups = job
    rows = []
    detail = {key: [] for key in ("inventory", "orders", "weeks", "candidates")}
    for mode in RULES:
        stats, log = simulate(mode, scene, budget, seed, data, cfg, backend,
                              seed == cfg["seed"], groups=groups)
        rows.append(stats)
        for key in detail:
            detail[key].extend(log[key])
    return rows, detail


def trials(jobs, workers):
    if workers <= 1:
        yield from map(one, jobs)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(one, jobs, chunksize=1)


def compute(out, cfg, source, path, budgets, scenes, reps, backend, workers):
    sales, cleaning = load_sales(source, path, cfg)
    return compute_from_sales(out, cfg, source, path, budgets, scenes, reps, backend, workers,
                              sales, cleaning)


def compute_from_sales(out, cfg, source, path, budgets, scenes, reps, backend, workers,
                       sales, cleaning, *, frozen=None):
    """对已按研究窗口和商品范围过滤的交易执行同一套回放及 SQL 审计。"""
    prepared = prepare(sales, cfg) if frozen is None else prepare_frozen_cohort(sales, cfg, frozen)
    days, val, test, sku, y, daily = prepared
    groups = None if frozen is None else sku.training_status.to_numpy()
    extended = cfg.get("forecast_set", "extended" if source == "uci" else "basic") == "extended"
    winners, accuracy = validate(y, val, test, sku, extended)
    m = market(sku, cfg)
    data = (days, test, y, m, winners)
    print(f"{source} / {len(sku)} SKU / {len(days)-test} 个测试日 / {reps} 组随机数", flush=True)
    jobs = [(b, s, cfg["seed"] + i, data, cfg, backend, groups)
            for i in range(reps) for b in budgets for s in scenes]
    history = {k: [] for k in ("inventory", "orders", "weeks", "candidates")}
    records = []
    for i, (rows, logs) in enumerate(trials(jobs, workers), 1):
        records.extend(rows)
        for key in history:
            history[key].extend(logs[key])
        if i == len(jobs) or i % max(1, len(jobs)//10) == 0:
            print(f"已完成 {i}/{len(jobs)} 组配对实验", flush=True)
    runs = pd.DataFrame(records)
    pairs, summary = paired_summary(runs)
    if len(pairs) != 3 * len(jobs) or pairs.groupby(KEY).demand.nunique().ne(1).any():
        raise RuntimeError("三策略需求路径不一致或运行不完整。")
    versions = {"python": sys.version.split()[0], "scipy": scipy.__version__,
                "numpy": np.__version__, "pandas": pd.__version__}
    if backend == "pulp":
        import pulp
        versions["pulp"] = pulp.__version__
    meta = dict(source=source, source_file=path.name if source=="uci" else None,
                forecast_models=accuracy.model.unique().tolist(),
                source_sha256=digest(path) if source=="uci" else None,
                backend=backend, versions=versions, config=cfg, budgets=budgets, scenes=scenes,
                repeats=reps, detail_seed=cfg["seed"], normal_spend=m.normal_spend/100,
                calendar_days=len(days)-test, event_start=str(days[test+cfg["event_offset"]].date()),
                event_last=str(days[test+cfg["event_offset"]+cfg["event_days"]-1].date()))
    detail = {k:pd.DataFrame(rows) for k, rows in history.items()}
    if detail["orders"].empty:
        detail["orders"] = pd.DataFrame(columns=KEY + ["policy", "date", "sku", "abc", "supplier",
                "units", "unit_price", "spend", "eta", "stock", "inbound", "forecast"])
    suppliers = pd.DataFrame.from_dict({k: cfg["suppliers"][k] for k in "ABC"}, orient="index").rename_axis("supplier").reset_index()
    suppliers["weekly_cap"] = m.capacity
    tables = {"sales":daily, "products":sku.reset_index(), "suppliers":suppliers, "cleaning":cleaning,
              "forecasts":accuracy, "runs":pairs, "summary":summary, **detail}
    tables["health"] = inventory_health(tables["inventory"], tables["products"])
    tables["performance"] = supplier_performance(tables["orders"], suppliers, meta)
    with closing(sqlite3.connect(out / "resilistock.db")) as db, db:
        for name, frame in tables.items():
            frame.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig", float_format="%.8f")
            frame.to_sql(name, db, index=False, if_exists="fail", chunksize=3000)
        db.executescript((ROOT / "sql" / "indexes.sql").read_text(encoding="utf-8"))
        check = pd.read_sql_query((ROOT / "sql" / "audit.sql").read_text(encoding="utf-8"), db)
        if check.errors.sum() != 0:
            raise RuntimeError(check.to_string())
        check.to_csv(out / "audit.csv", index=False, encoding="utf-8-sig")
    (out/"run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta
