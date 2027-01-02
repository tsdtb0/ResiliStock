"""逐轮恢复指标，以及首轮库存与供货明细。"""
import numpy as np
import pandas as pd

KEYS = ["budget_ratio", "scenario", "policy", "seed"]


def sustained_day(requested, filled, threshold):
    """从冲击后的第 1 天起，找两个连续且不重叠的达标周，返回确认日。"""
    if len(requested) < 14:
        return np.nan
    def weekly(values):
        sums = np.r_[0, np.cumsum(values)]
        return sums[7:] - sums[:-7]
    need = weekly(requested)
    good = (need > 0) & (weekly(filled) >= threshold * need)
    hits = np.flatnonzero(good[:-7] & good[7:])
    return int(hits[0]) + 14 if hits.size else np.nan


def resilience(requested, filled, a_mask, cfg, scenario):
    """S0 使用同一日历段作对照。没有完整随访的固定期限指标保留空值。"""
    start = cfg["event_offset"]
    end = start + cfg["event_days"]
    need = requested.sum(axis=1)
    served = filled.sum(axis=1)
    volume = need[start:end].sum()
    result = dict(event_fill=served[start:end].sum() / volume if volume else np.nan,
                  lost_through_28=int((need - served)[start:end+28].sum())
                  if len(need) >= end + 28 else np.nan)
    target = cfg["recovery_target"]
    day = a_day = np.nan
    if scenario != "S0":
        day = sustained_day(need[end:], served[end:], target)
        a_day = sustained_day(requested[end:, a_mask].sum(axis=1),
                              filled[end:, a_mask].sum(axis=1), target)
    result.update(stable_day=day, stable_a_day=a_day)
    for limit in (14, 28):
        result[f"stable_{limit}"] = (int(day <= limit) if scenario != "S0"
                                     and len(need) >= end + limit else np.nan)
    return result


def inventory_health(inventory, products):
    daily = inventory.assign(stockout=(inventory.lost > 0).astype(int))
    item = daily.groupby(KEYS + ["sku"], as_index=False).agg(
        demand=("demand", "sum"), filled=("filled", "sum"), lost=("lost", "sum"),
        stockout_days=("stockout", "sum"), mean_units=("closing", "mean"))
    item = item.merge(products[["sku","abc","xyz","cost_pence"]], on="sku", validate="many_to_one")
    item["fill"] = item.filled / item.demand.where(item.demand > 0)
    item["mean_value"] = item.pop("cost_pence") * item.mean_units / 100
    return item


def supplier_performance(orders, suppliers, meta):
    """按件数加权，模拟到货日包含期末仍在途的订单。"""
    cols = KEYS + ["supplier","lines","units","spend","unit_share","mean_lead","on_time","end_inbound"]
    if orders.empty:
        return pd.DataFrame(columns=cols)
    df = orders.merge(suppliers[["supplier","lead"]], on="supplier", validate="many_to_one")
    dates = pd.to_datetime(df.date)
    eta = pd.to_datetime(df.eta)
    transit = (eta - dates).dt.days
    delayed = ((df.scenario == "S3") & (df.supplier != "C") &
               dates.between(meta["event_start"], meta["event_last"]))
    df["unit_days"] = df.units * transit
    df["timely_units"] = df.units * (transit <= df.lead + 7 * delayed.astype(int))
    df["end_inbound"] = df.units * (eta > pd.Timestamp(meta["config"]["end"]))
    by = df.groupby(KEYS + ["supplier"], as_index=False).agg(
        lines=("sku","size"), units=("units","sum"), spend=("spend","sum"),
        unit_days=("unit_days","sum"), timely_units=("timely_units","sum"),
        end_inbound=("end_inbound","sum"))
    by["unit_share"] = by.units / by.groupby(KEYS).units.transform("sum")
    by["mean_lead"] = by.unit_days / by.units
    by["on_time"] = by.timely_units / by.units
    return by[cols]
