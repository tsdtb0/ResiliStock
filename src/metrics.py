"""从首轮模拟流水计算库存与供货指标。"""
import pandas as pd

KEYS = ["budget_ratio", "scenario", "policy", "seed"]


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
