"""在 Kaufland 公开销量与补货主数据上独立复验。"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import pandas as pd
import scipy

from .a_service import audit_batch
from .data import digest, prepare
from .download import RAW
from .experiment import ROOT
from .forecast import predict, validate
from .planning import RetailRules, market
from .resilience_study import ARMS as ORIGINAL, SCENES
from .simulation import simulate

CASE = "https://www.datasciencesociety.net/kaufland-case-2020/"
BASE = "https://datacases.s3.us-east-2.amazonaws.com/datathon-2020/kaufland/"
FILES = {
    "datathon_masterdata.csv": "b9015dd723f08fec9f8b6d7df2eff293a82cd3928de6d6b3cced8ed250d954d3",
    "datathon_sales.csv": "781e4510279cccb004d7a8005337b2b40686e4d237864ee246d844233503fb6e",
}
ARMS = {a: p for a, p in ORIGINAL.items() if not a.startswith("full")}
ARMS["fixed"] = ("P1", "fulfilled_only")
ARMS["case_priority"] = ARMS["priority"]
BOOT = dict(seed=20270102, reps=10000)
# 固定原表和日历下的训练销量与模拟期初总量。供无原表的归档复核独立核账。
TRAIN_UNITS, OPENING = 101389, 12196


def panel(budget=.75, storage_scale=1., enforce=True, scenes=("S4",), eta="promised"):
    return dict(budget=budget, storage_scale=storage_scale, enforce_pack=enforce, scenes=list(scenes),
                eta_visibility=eta)


PANELS = dict(unit=panel(enforce=False, scenes=SCENES), pack=panel(scenes=SCENES),
              budget_50=panel(budget=.5), budget_100=panel(budget=1.),
              storage_half=panel(storage_scale=.5), storage_double=panel(storage_scale=2.),
              confirmed=panel(eta="confirmed"))


def config():
    base = json.loads((ROOT / "config/base.json").read_text(encoding="utf-8"))
    return dict(base, start="2019-01-02", validation="2019-06-01", test="2019-08-01",
                end="2019-11-30", n_sku=69, service_target=.90)


def read_inputs(folder, download):
    frames = []
    for name, expected in FILES.items():
        path = folder / ("k_" + name)
        if download and not path.exists():
            with urlopen(BASE + name, timeout=90) as response:
                data = response.read(2 * 1024**2)
            if sha256(data).hexdigest() != expected:
                raise ValueError(f"下载版本不符，未保存 {name}")
            folder.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(data)
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"缺少指定版本的 {path}，可用 --download 下载到空目录")
        frame = pd.read_csv(path, sep=";", decimal=",", encoding="cp1252", dtype={"item_id": str})
        frame.columns = frame.columns.str.strip()
        frames.append(frame.rename(columns={"item_id": "sku"}))
    return frames


def cohort(master, sales, cfg):
    """先固定主数据范围，检查逐日覆盖，再按训练期正销量日筛选。"""
    items = master.set_index("sku", verify_integrity=True)
    days = pd.date_range(cfg["start"], cfg["end"])
    horizon = len(days) - days.get_loc(cfg["test"])
    pieces = items[items.unit.str.strip() == "ST"]
    eligible = pieces.loc[pieces.mhd >= horizon]
    integers = eligible[["order_qty", "transport_qty", "min_stock", "max_stock"]]
    if (eligible.index.isna().any() or not integers.mod(1).eq(0).all().all()
            or not integers[["order_qty", "transport_qty"]].gt(0).all().all()
            or (eligible.min_stock < 0).any() or (eligible.max_stock < eligible.min_stock).any()
            or not np.isfinite(eligible[["item_prio", "storage_cost"]]).all().all()
            or (eligible.storage_cost < 0).any()):
        raise ValueError("商品主数据的订货、托盘、陈列或费率参数无效")
    s = sales.rename(columns={"the_date": "date", "sold_qty": "qty"})
    s["date"] = pd.to_datetime(s.date, format="%Y-%m-%d")
    s = s[s.sku.isin(eligible.index) & s.date.isin(days)].copy()
    if (s.duplicated(["date", "sku"]).any() or len(s) != len(eligible) * len(days)
            or not s.qty.mod(1).eq(0).all()):
        raise ValueError("商品日销量缺失、重复或含非整数")
    negative = int((s.qty < 0).sum())
    positive = s.loc[s.qty > 0, ["date", "sku", "qty"]].copy()
    positive["qty"] = positive.qty.astype(int)
    positive["revenue"] = positive.qty  # 参考价统一为 1 点，ABC 仅依赖训练销量
    days, val, test, sku, y, daily = prepare(positive, cfg)
    info = dict(items=len(items), pieces=len(pieces), shelf_life_eligible=len(eligible),
                selected=len(sku), negative_days=negative, calendar_days=len(days),
                sales_rows=len(sales), test_units=int(y[test:].sum()))
    return days, val, test, sku, y, daily, eligible.loc[sku.index], info


def calibrated(sku, items, cfg, spec):
    x = items.loc[sku.index]
    m = market(sku, cfg)
    m.retail = RetailRules(x.order_qty.to_numpy(int), x.min_stock.to_numpy(int),
                           x.max_stock.to_numpy(int), x.storage_cost.to_numpy(float) * spec["storage_scale"],
                           x.item_prio.to_numpy() >= .25, x.transport_qty.to_numpy(int),
                           spec["enforce_pack"])
    return m


def holdout(y, test, winners):
    """实际观测销量的向前滚动预测，与受模拟库存截断的销量分开。"""
    rows = []
    for t in range(test, len(y), 7):
        actual = y[t:t+7]
        for model, selected in (("MA28", np.zeros_like(winners)), ("selected", winners)):
            err = predict(y[:t], selected) - actual
            rows.append(dict(week=1 + (t - test) // 7, model=model, days=len(actual),
                             units=actual.sum(), absolute=np.abs(err).sum(), error=err.sum()))
    return pd.DataFrame(rows)


def replay(job):
    name, seed, cfg, data = job
    spec = PANELS[name]
    rows, traces = [], {}
    for arm, (policy, mode) in ARMS.items():
        options = dict(cfg, demand_visibility=mode, eta_visibility=spec["eta_visibility"],
                       a_priority=arm == "priority",
                       case_priority=arm == "case_priority")
        for scene in spec["scenes"]:
            row, log = simulate(policy, scene, spec["budget"], seed, data, options, "scipy",
                                trace=seed == cfg["seed"])
            rows.append(dict(panel=name, arm=arm, **row))
            if seed == cfg["seed"]:
                traces[arm, scene] = log
    return rows, traces


def audit(daily, sku, frame, logs, name, m):
    # 通过首种子订单和库存明细独立复算倍数违规数及超架费用。
    for row in frame[frame.seed == frame.seed.min()].itertuples():
        trace = logs[row.arm, row.scenario]
        orders = pd.DataFrame(trace["orders"])
        pack = pd.Series(m.retail.pack, index=m.names)
        invalid = (orders.units % orders.sku.map(pack) != 0).sum()
        closing = pd.DataFrame(trace["inventory"]).pivot(index="date", columns="sku", values="closing")
        excess = np.maximum(0, closing[m.names].to_numpy() - m.retail.display_max)
        if (len(orders) != row.order_lines or invalid != row.nonmultiple_lines
                or abs((excess @ m.retail.storage).sum() - row.holding) > 1e-7):
            raise ValueError("首轮订货倍数或超架费用与明细不一致")
    for arm, (policy, mode) in ARMS.items():
        if policy == "P3":
            p2 = "sold_2" if mode == "fulfilled_only" else "adjust_2"
            controls = frame[frame.arm.isin(["fixed", p2])]
            subset = [logs[a, s] for a in ("fixed", p2, arm) for s in PANELS[name]["scenes"]]
            checks = audit_batch(daily, sku, controls, frame[frame.arm == arm], subset)
            yield checks.assign(panel=name, arm=arm)


def study(master, sales, reps, workers):
    cfg = config()
    days, val, test, sku, y, daily, items, info = cohort(master, sales, cfg)
    if (y[:val].sum() != TRAIN_UNITS
            or np.ceil(cfg["starting_days"] * sku["mean"]).sum() != OPENING):
        raise ValueError("训练销量或期初库存与校准样本不一致")
    winners, _ = validate(y, val, test, sku, extended=True)
    print(info, flush=True)
    seeds = list(range(cfg["seed"], cfg["seed"] + reps))
    records, checks = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, spec in PANELS.items():
            m = calibrated(sku, items, cfg, spec)
            data = days, test, y, m, winners
            rows, traces = [], {}
            jobs = [(name, seed, cfg, data) for seed in seeds]
            for i, (batch, detail) in enumerate(pool.map(replay, jobs), 1):
                rows.extend(batch)
                traces.update(detail)
                if i % 5 == 0 or i == reps:
                    print(name, i, "/", reps, flush=True)
            frame = pd.DataFrame(rows)
            checks.extend(audit(daily, sku, frame, traces, name, m))
            records.append(frame)
    fields = ["order_qty", "transport_qty", "min_stock", "max_stock", "storage_cost", "mhd"]
    calibration = items[fields].describe().T.reset_index(names="field")
    info.update(priority=int((items.item_prio >= .25).sum()), class_a=int((sku.abc == "A").sum()),
                overlap=int(((items.item_prio >= .25) & (sku.abc == "A")).sum()),
                models=np.bincount(winners, minlength=4).tolist())
    meta = dict(study="kaufland", source=CASE, base_url=BASE, files=FILES, config=cfg, cohort=info,
                seeds=seeds, panels=PANELS, arms=ARMS, backend="scipy", bootstrap=BOOT,
                versions=dict(python=sys.version.split()[0], scipy=scipy.__version__,
                              numpy=np.__version__, pandas=pd.__version__))
    return dict(runs=pd.concat(records, ignore_index=True), audit=pd.concat(checks, ignore_index=True),
                calibration=calibration, holdout=holdout(y, test, winners)), meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "results/kaufland")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--reps", type=int, default=30)
    args = parser.parse_args()
    out = args.output.resolve()
    if not 2 <= args.reps <= 30 or not 1 <= args.workers <= 30:
        parser.error("重复次数为 2 至 30，进程数为 1 至 30")
    if out.exists() or ROOT / "examples" in out.parents:
        parser.error("请选择 examples 外的新目录")
    frames, meta = study(*read_inputs(args.input, args.download), args.reps, args.workers)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "batch"
        stage.mkdir()
        for name, frame in frames.items():
            frame.to_csv(stage / f"{name}.csv", index=False, float_format="%.8f")
        (stage / "study.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        from .kaufland_report import process
        process(stage, write=True)
        stage.rename(out)
    print("已保存", out)


if __name__ == "__main__":
    main()
