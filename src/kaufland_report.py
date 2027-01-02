"""只根据公开的逐轮结果和留出周误差，复算 Kaufland 的配对结果。"""
import numpy as np
import pandas as pd

from .archive import check_audit, compare, read_json, verify_runs
from .kaufland import ARMS, BASE, BOOT, CASE, FILES, OPENING, PANELS, TRAIN_UNITS, config

KEY = ["panel", "scenario", "arm"]
EFFECTS = (("adjust_2", "sold_2"), ("adjust_3", "sold_3"), ("adjust_3", "adjust_2"),
           ("adjust_3", "fixed"), ("priority", "adjust_3"), ("case_priority", "adjust_3"),
           ("case_priority", "priority"))
RATES = ("fill", "fill_a", "fill_case", "fill_other", "priority_empty", "priority_below_min",
         "below_min")
# 固定版本的公开输入应生成同一份训练名单和验证期选型。
COHORT = dict(items=102, pieces=96, shelf_life_eligible=69, selected=69, negative_days=2,
              calendar_days=333, sales_rows=37026, test_units=100938, priority=3, class_a=9,
              overlap=2, models=[17, 26, 0, 26])


def verify_inputs(meta, calibration, holdout):
    seeds = meta["seeds"]
    cfg = config()
    if (meta["study"] != "kaufland" or meta["source"] != CASE or meta["base_url"] != BASE
            or meta["files"] != FILES or meta["config"] != cfg or meta["panels"] != PANELS
            or meta["cohort"] != COHORT or meta["bootstrap"] != BOOT or meta["backend"] != "scipy"
            or meta["arms"] != {k: list(v) for k, v in ARMS.items()} or not 2 <= len(seeds) <= 30
            or seeds != list(range(cfg["seed"], cfg["seed"] + len(seeds)))):
        raise ValueError("Kaufland 研究来源、名单、参数或种子不符")
    cal = calibration.set_index("field", verify_integrity=True)
    values = cal[["min", "25%", "50%", "75%", "max"]].to_numpy()
    if (set(cal.index) != {"order_qty", "transport_qty", "min_stock", "max_stock", "storage_cost", "mhd"}
            or not cal["count"].eq(cfg["n_sku"]).all() or not np.isfinite(cal).all().all()
            or (np.diff(values, axis=1) < 0).any() or cal["min"].min() <= 0
            or cal.at["mhd", "min"] < 122
            or cal.loc["order_qty", ["min", "50%", "max"]].tolist() != [1, 12, 600]):
        raise ValueError("校准字段、样本量或分位数无效")
    observed = holdout.pivot(index="week", columns="model", values="units")
    if (set(observed) != {"MA28", "selected"} or observed.index.tolist() != list(range(1, 19))
            or not observed.MA28.eq(observed.selected).all() or observed.MA28.sum() != COHORT["test_units"]
            or not holdout.days.eq(np.where(holdout.week == 18, 3, 7)).all()
            or not np.isfinite(holdout[["absolute", "error", "units"]]).all().all()
            or (holdout.absolute < holdout.error.abs() - 1e-7).any()):
        raise ValueError("留出期销量、周次或预测误差不符")


def unit_ceiling(cfg, ratio, scene):
    """放宽供货、到货、商品结构和整批限制。仅保留周预算，每件按最低采购价计。"""
    train_days = (pd.Timestamp(cfg["validation"]) - pd.Timestamp(cfg["start"])).days
    horizon = (pd.Timestamp(cfg["end"]) - pd.Timestamp(cfg["test"])).days + 1
    price = round(100 * cfg["cost_share"])
    limit = round(7 * TRAIN_UNITS * price * ratio / train_days)
    units = OPENING
    for t in range(0, horizon, 7):
        shock = scene == "S4" and 0 <= t - cfg["event_offset"] < cfg["event_days"]
        units += (limit * 80 // 100 if shock else limit) // price
    return units


def verify(runs, audit, seeds):
    if set(runs.panel) != set(PANELS) or set(audit.panel) != set(PANELS):
        raise ValueError("实验组不完整")
    optimized = {a for a, (p, _) in ARMS.items() if p == "P3"}
    cfg = config()
    for panel, spec in PANELS.items():
        frame, checks = runs[runs.panel == panel], audit[audit.panel == panel]
        if set(frame.arm) != set(ARMS) or set(checks.arm) != optimized:
            raise ValueError("策略或 SQL 审计缺失")
        for arm, (policy, _) in ARMS.items():
            verify_runs(frame[frame.arm == arm], [spec["budget"]], spec["scenes"], seeds, [policy])
            if policy == "P3":
                check_audit(checks[checks.arm == arm])
        if spec["enforce_pack"] and not frame.nonmultiple_lines.eq(0).all():
            raise ValueError("存在不符合订货倍数的订单")
        for scene, group in frame.groupby("scenario"):
            if (group.filled > unit_ceiling(cfg, spec["budget"], scene)).any():
                raise ValueError("满足件数超过仅按周预算推算的上限")
    # 参考采购价统一，可从扣除溢价的支出反推总订货量，覆盖每一轮。
    ordered = (runs.spend - runs.premium) / cfg["cost_share"]
    if not np.allclose(OPENING + ordered, runs.filled + runs.end_stock + runs.end_inbound,
                       rtol=0, atol=1e-6):
        raise ValueError("按采购支出反推的订货量与期末库存或在途不平衡")
    counts = runs[["order_lines", "nonmultiple_lines", "case_filled", "case_demand"]]
    if (not counts.mod(1).eq(0).all().all() or (counts < 0).any().any()
            or not runs.order_lines.gt(0).all() or (runs.nonmultiple_lines > runs.order_lines).any()
            or not runs.pallet_equivalent.gt(0).all()):
        raise ValueError("订单行数或数量无效")
    if (runs.groupby("scenario")[["demand", "case_demand"]].nunique().ne(1).any().any()
            or not runs.loc[runs.scenario != "S4", "demand"].eq(COHORT["test_units"]).all()
            or not runs.case_demand.between(1, runs.demand - 1).all()
            or not runs.case_filled.between(0, runs.case_demand).all()
            or not (runs.filled - runs.case_filled).between(0, runs.demand - runs.case_demand).all()
            or not np.allclose(runs.fill_case, runs.case_filled / runs.case_demand, atol=1e-8, rtol=0)
            or not np.allclose(runs.lost_margin, .4 * (runs.demand - runs.filled), atol=1e-8, rtol=0)):
        raise ValueError("需求配对、丢失毛利或重点商品数量不一致")
    for field in ("below_min", "priority_empty", "priority_below_min", "fill_a", "event_fill"):
        if not runs[field].between(0, 1).all():
            raise ValueError(f"{field} 比例无效")
    if (runs.priority_empty > runs.priority_below_min).any():
        raise ValueError("重点商品日末空架率超过陈列不足率")
    normal = runs.scenario.eq("S0")
    if (runs.loc[normal, ["stable_day", "stable_28"]].notna().any().any()
            or not runs.loc[~normal, "stable_28"].eq(runs.loc[~normal, "stable_day"].le(28)).all()):
        raise ValueError("持续恢复记录不符")


def summary(runs):
    by = runs.groupby(KEY)
    table = by[["total_cost", "holding", "lost_margin", "premium", "spend", *RATES,
                "avg_inventory", "end_stock", "end_inbound", "pallet_equivalent",
                "event_fill", "lost_through_28", "stable_28"]].mean()
    table["n"] = by.size()
    table["lines"] = by.order_lines.sum()
    table["nonmultiple"] = by.nonmultiple_lines.sum()
    table["nonmultiple_share"] = table.nonmultiple / table.lines
    cfg = config()
    table["unit_ceiling"] = [unit_ceiling(cfg, PANELS[p]["budget"], s) for p, s, _ in table.index]
    table["fill_ceiling"] = (table.unit_ceiling / by.demand.first()).clip(upper=1)
    return table.reset_index()


def comparisons(runs, seeds):
    """共同种子成对抽样，同组策略差与同策略整批约束差分开。"""
    draws = np.random.default_rng(BOOT["seed"]).integers(len(seeds), size=(BOOT["reps"], len(seeds)))
    groups = {key: g.set_index("seed").loc[seeds] for key, g in runs.groupby(KEY)}
    rows = []
    for (panel, scene, arm), current in groups.items():
        controls = [(panel, ref) for a, ref in EFFECTS if a == arm]
        if panel == "pack":
            controls.append(("unit", arm))
        for base, ref in controls:
            other = groups[base, scene, ref]
            for metric in ("total_cost", "holding", *RATES, "lost_through_28"):
                diff = (current[metric] - other[metric]).to_numpy() * (100 if metric in RATES else 1)
                low, high = np.quantile(diff[draws].mean(axis=1), [.025, .975])
                rows.append(dict(panel=panel, scenario=scene, arm=arm, baseline=base, reference=ref,
                                 metric=metric, n=len(diff), delta=diff.mean(), low=low, high=high))
    return pd.DataFrame(rows)


def process(folder, *, write=False):
    meta = read_json(folder / "study.json")
    runs, audit, calibration, holdout = [pd.read_csv(folder / f"{name}.csv")
                                         for name in ("runs", "audit", "calibration", "holdout")]
    verify_inputs(meta, calibration, holdout)
    verify(runs, audit, meta["seeds"])
    runs["fill_other"] = (runs.filled - runs.case_filled) / (runs.demand - runs.case_demand)
    forecast = holdout.groupby("model")[["days", "units", "absolute", "error"]].sum().reset_index()
    forecast["wape"] = forecast.absolute / forecast.units
    forecast["bias_rate"] = forecast.error / forecast.units
    results = {"forecast": (forecast, ["model"]), "summary": (summary(runs), KEY),
               "comparison": (comparisons(runs, meta["seeds"]), KEY + ["baseline", "reference", "metric"])}
    for name, (frame, keys) in results.items():
        path = folder / f"{name}.csv"
        if write:
            frame.to_csv(path, index=False, float_format="%.8f")
        else:
            compare(name, pd.read_csv(path), frame, keys)
    print(f"{folder.name} · {len(runs)} 条回放 · {len(audit)} 条 SQL 记录，"
          "已核对订货倍数、重点商品、留出周预测和配对差。")
