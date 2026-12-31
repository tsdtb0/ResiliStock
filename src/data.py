"""数据入口。UCI 交易只作需求代理，模拟输入单独生成。"""
from pathlib import Path
import hashlib
import re
import numpy as np
import pandas as pd

KEYS = {"invoice": "invoice", "invoiceno": "invoice", "stockcode": "sku",
        "quantity": "qty", "invoicedate": "date", "price": "price", "unitprice": "price"}


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def generate(cfg):
    """本地合成样本，保留间歇需求、工作日波动和几条无效交易。"""
    rng = np.random.default_rng(cfg["seed"])
    days = pd.date_range(cfg["start"], cfg["end"])
    n = max(48, cfg["n_sku"] + 6)
    level = np.geomspace(22, 1.8, n)
    freq = np.resize([.95, .78, .55, .28, .14], n)
    trend = np.linspace(.98, 1.12, len(days))[:, None]
    weekly = np.where(days.dayofweek >= 5, .72, 1.12)[:, None]
    active = rng.random((len(days), n)) < freq
    units = active * rng.poisson(level * weekly * trend)
    i, j = np.nonzero(units)
    prices = rng.integers(180, 2400, n) / 100
    df = pd.DataFrame({"Invoice": np.arange(len(i)) + 700000, "StockCode": 20001 + j,
                       "Quantity": units[i, j], "InvoiceDate": days[i], "Price": prices[j]})
    dirty = pd.DataFrame([["C9876", "20001", -1, days[10], 9.0],
                          ["9877", "POST", 2, days[12], 2.5],
                          ["9878", "20002", 0, days[4], 3.0],
                          ["9879", "20004", 2, days[6], 0.0]], columns=df.columns)
    return pd.concat([df, dirty], ignore_index=True)


def clean(df, cfg):
    df = df.rename(columns={k: KEYS.get(re.sub("[^a-z]", "", str(k).lower()), k)
                            for k in df.columns})
    missing = sorted(set(KEYS.values()) - set(df.columns))
    if missing:
        raise ValueError(f"交易表缺少字段 {missing}。需要 Invoice、StockCode、Quantity、InvoiceDate、Price。")
    df = df[["invoice", "sku", "qty", "date", "price"]].copy()
    for col in ("sku", "invoice"):
        df[col] = (df[col].astype("string").str.strip().str.upper()
                   .str.replace(r"\.0$", "", regex=True).fillna(""))
    df["date"] = pd.to_datetime(df.date, errors="coerce").dt.normalize()
    for col in ("qty", "price"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    masks = {
        "out_of_window": ~df.date.between(cfg["start"], cfg["end"]),
        "cancel_or_missing": df.invoice.eq("") | df.invoice.str.startswith("C"),
        "non_product_code": ~df.sku.str.fullmatch(r"[0-9]{5}[A-Z]{0,2}"),
        "bad_quantity": ~np.isfinite(df.qty) | df.qty.le(0) | df.qty.mod(1).ne(0),
        "bad_price": ~np.isfinite(df.price) | df.price.lt(.01),
    }
    keep = pd.Series(True, index=df.index)
    log = {"input_rows": len(df)}
    for name, bad in masks.items():
        log[name] = int((keep & bad).sum())
        keep &= ~bad
    df = df.loc[keep].copy()
    df["qty"] = df.qty.astype("int64")
    df["revenue"] = df.qty * df.price
    log["valid_before_overlap"] = len(df)
    # 不假设同一发票下的相同行是重复录入
    return df[["date", "sku", "qty", "revenue"]], log


def load_sales(source, path, cfg):
    if source == "demo":
        frames = [("synthetic", generate(cfg))]
    elif source == "uci":
        if not path.is_file() or path.suffix.lower() != ".xlsx":
            raise FileNotFoundError(f"请把解压后的 UCI 工作簿放在 {path}，或指定 --input。不会自动改用演示数据。")
        # UCI 原工作簿按年份分表。只读取需要的交易列，不保存客户标识。
        book = pd.ExcelFile(path, engine="openpyxl")
        frames = ((name, book.parse(name, usecols=lambda k:
                   re.sub("[^a-z]", "", str(k).lower()) in KEYS)) for name in book.sheet_names)
    else:
        raise ValueError("source 必须是 demo 或 uci")
    parts, logs = [], []
    for seq, (name, raw) in enumerate(frames):
        df, audit = clean(raw, cfg)
        audit.update(sheet=name, overlap_removed=0)
        df["sheet_idx"] = seq
        parts.append(df)
        logs.append(audit)
    if source == "uci":
        book.close()
    sales = pd.concat(parts, ignore_index=True)
    if sales.empty:
        raise ValueError("清洗后无有效销售，请检查列名、日期和商品编码。")
    # 仅在 UCI 按年份分表的约定下用后表覆盖重叠自然日，防止 2010-12 重计
    duplicate = sales.sheet_idx.ne(sales.groupby("date").sheet_idx.transform("max"))
    for i, log in enumerate(logs):
        log["overlap_removed"] = int((duplicate & sales.sheet_idx.eq(i)).sum())
        log["kept_rows"] = log["valid_before_overlap"] - log["overlap_removed"]
    sales = sales.loc[~duplicate, ["date", "sku", "qty", "revenue"]].copy()
    return sales, pd.DataFrame(logs)


def _training(sales, cfg):
    days = pd.date_range(cfg["start"], cfg["end"])
    val = days.get_loc(cfg["validation"])
    test = days.get_loc(cfg["test"])
    if not (56 <= val < test - 6 and test + cfg["event_offset"] + cfg["event_days"] + 7 <= len(days)):
        raise ValueError("请依次设置训练、验证、测试区间并为事件后保留至少 7 天。")
    if not ((sales.date < days[val]).any()
            and ((sales.date >= days[val]) & (sales.date < days[test])).any()
            and (sales.date >= days[test]).any()):
        raise ValueError("训练、验证或测试区间整段缺失，不能自动补零。")
    train = sales[sales.date < days[val]]
    pool = train.groupby("sku").agg(active=("date", "nunique"), units=("qty", "sum"),
                                    train_revenue=("revenue", "sum"))
    return days, val, test, pool


def prepare(sales, cfg):
    days, val, test, pool = _training(sales, cfg)
    pool = pool.loc[pool.active >= cfg["min_active_days"]].sort_values(
        ["train_revenue", "sku"], ascending=[False, True])
    n = cfg["n_sku"]
    if len(pool) < n:
        raise ValueError(f"训练期仅 {len(pool)} 个 SKU 满足活跃日门槛，需要 {n} 个。")
    # 按销售额排名等距抽取，保留头部和长尾
    sku = pool.iloc[np.linspace(0, len(pool) - 1, n, dtype=int)].copy()
    sku["reference_price"] = (sku.train_revenue / sku.units).round(4)
    return _complete(sales, cfg, days, val, test, sku)


def prepare_frozen_cohort(sales, cfg, frozen):
    """只按早期名单补齐训练统计。后期活跃门槛只分组，不参与入选。"""
    sales = sales.loc[sales.date.between(cfg["start"], cfg["end"])]
    ref = frozen.set_index("sku", verify_integrity=True).reference_price
    if len(ref) != cfg["n_sku"] or ref.index.isna().any():
        raise ValueError("冻结名单与预期商品数不符")
    if not np.isfinite(ref).all() or (ref <= 0).any():
        raise ValueError("早期训练参考价必须为有限正数")
    days, val, test, pool = _training(sales, cfg)
    sku = pool.reindex(ref.index, fill_value=0).sort_values(
        ["train_revenue", "sku"], ascending=[False, True])
    if sku.train_revenue.sum() <= 0:
        raise ValueError("冻结名单在当前训练期没有收入，无法建立采购基准")
    zero = sku.units.eq(0)
    sku["training_status"] = np.select(
        [zero, sku.active < cfg["min_active_days"]], ["zero", "low_activity"], default="qualified")
    sku["price_source"] = np.where(zero, "early_train_carry", "late_train")
    price = (sku.train_revenue / sku.units.mask(zero)).round(4)
    sku["reference_price"] = price.where(~zero, ref)
    return _complete(sales, cfg, days, val, test, sku)


def _complete(sales, cfg, days, val, test, sku):
    n = len(sku)
    sku["cost_pence"] = (sku.reference_price * 100 * cfg["cost_share"]).round().clip(lower=1).astype(int)
    selected = sales.loc[sales.sku.isin(sku.index)]
    by_day = selected.groupby(["date", "sku"])[["qty", "revenue"]].sum()
    grid = pd.MultiIndex.from_product([days, sku.index], names=["date", "sku"])
    daily = by_day.reindex(grid, fill_value=0).reset_index()
    y = daily.qty.to_numpy(dtype=int).reshape(len(days), n)
    tr = y[:val]
    sku["mean"] = tr.mean(axis=0)
    sku["sd"] = tr.std(axis=0, ddof=1)
    prev = (sku.train_revenue.cumsum() - sku.train_revenue) / sku.train_revenue.sum()
    sku["abc"] = np.select([prev < .80, prev < .95], ["A", "B"], default="C")
    complete = tr[:len(tr)//7*7].reshape(-1, 7, n).sum(axis=1)
    cv = complete.std(axis=0, ddof=1) / np.maximum(complete.mean(axis=0), 1e-9)
    sku["weekly_cv"] = cv
    sku["xyz"] = np.select([cv <= .50, cv <= 1], ["X", "Y"], default="Z")
    if "training_status" in sku:
        sku.loc[sku.train_revenue.eq(0), "abc"] = "C"
        unknown = complete.sum(axis=0) == 0
        sku.loc[unknown, "weekly_cv"] = np.nan
        sku.loc[unknown, "xyz"] = "U"
    daily["date"] = daily.date.dt.strftime("%Y-%m-%d")
    return days, val, test, sku, y, daily
