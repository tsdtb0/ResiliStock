"""从项目根目录运行 python run.py。缺省只做一个很小的离线演示。"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import json
import math
import shutil
import sys
from datetime import date, datetime
from pathlib import Path
from src.experiment import ROOT, compute, SCENES
from src.simulation import DEMAND_MODES


def validate_config(cfg, reps):
    """在加载销量或创建结果目录之前检查 JSON 的类型、取值和日历。"""
    required = {
        "seed", "n_sku", "start", "validation", "test", "end", "min_active_days",
        "cost_share", "holding_rate", "loss_factor", "starting_days", "event_offset",
        "event_days", "recovery_target", "planning_draws", "mip_gap", "suppliers",
    }
    optional = {"forecast_set", "service_target", "service_penalty", "a_service_penalty",
                "demand_visibility", "eta_visibility", "split_bc", "a_priority"}

    def fields(obj, need, allowed, prefix):
        if not isinstance(obj, dict):
            raise ValueError(f"{prefix} 必须是 JSON 对象。")
        missing, unknown = need - obj.keys(), obj.keys() - allowed
        if missing:
            raise ValueError(f"{prefix} 缺少字段：{', '.join(sorted(missing))}")
        if unknown:
            raise ValueError(f"{prefix} 未知字段：{', '.join(sorted(unknown))}")

    def integer(name, value, low, high=None):
        if type(value) is not int or value < low or (high is not None and value > high):
            raise ValueError(f"{name} 必须是有效范围内的整数（至少 {low}）。")

    def number(name, value, low, high=None, positive=False):
        try:
            finite = type(value) in (int, float) and math.isfinite(value)
        except OverflowError:
            finite = False
        if (not finite or value < low or (positive and value == low)
                or (high is not None and value > high)):
            raise ValueError(f"{name} 必须是有效范围内的有限数字。")

    fields(cfg, required, required | optional, "配置")
    integer("seed", cfg["seed"], 0, 2**63 - reps)
    integer("n_sku", cfg["n_sku"], 1, 500)
    for name in ("min_active_days", "event_days", "planning_draws"):
        integer(name, cfg[name], 1)
    integer("event_offset", cfg["event_offset"], 0)

    for name in ("holding_rate", "loss_factor", "starting_days"):
        number(name, cfg[name], 0)
    for name in ("cost_share", "recovery_target"):
        number(name, cfg[name], 0, 1, positive=True)
    number("mip_gap", cfg["mip_gap"], 0, .1)
    number("service_target", cfg.get("service_target", .9), 0, 1)
    number("service_penalty", cfg.get("service_penalty", 0), 0)
    number("a_service_penalty", cfg.get("a_service_penalty", 0), 0)
    if cfg.get("forecast_set", "basic") not in ("basic", "extended"):
        raise ValueError("forecast_set 必须为 basic 或 extended。")
    if cfg.get("demand_visibility", "requests") not in DEMAND_MODES:
        raise ValueError(f"demand_visibility 必须属于 {DEMAND_MODES}")
    if type(cfg.get("a_priority", False)) is not bool:
        raise ValueError("a_priority 必须为 true 或 false。")
    if cfg.get("eta_visibility", "confirmed") not in ("confirmed", "promised"):
        raise ValueError("eta_visibility 必须为 confirmed 或 promised。")
    if type(cfg.get("split_bc", False)) is not bool:
        raise ValueError("split_bc 必须为 true 或 false。")

    def calendar_date(name):
        value = cfg[name]
        try:
            parsed = date.fromisoformat(value)
            if value != parsed.isoformat() or not date(1677, 9, 22) <= parsed <= date(2262, 4, 11):
                raise ValueError
        except (TypeError, ValueError):
            raise ValueError(f"{name} 必须为有效的 YYYY-MM-DD 日期。") from None
        return parsed

    start, val, test, end = map(calendar_date, ("start", "validation", "test", "end"))
    if ((val-start).days < 56 or (test-val).days < 7
            or (end-test).days + 1 < cfg["event_offset"] + cfg["event_days"] + 7):
        raise ValueError("start/validation/test/end 顺序无效：训练至少 56 天，验证至少 7 天，事件后至少 7 天。")
    if cfg["min_active_days"] > (val-start).days:
        raise ValueError("min_active_days 不能超过训练天数。")

    fields(cfg["suppliers"], set("ABC"), set("ABC"), "suppliers")
    supplier_fields = {"lead", "factor", "on_time", "capacity_share"}
    for key in "ABC":
        rec = cfg["suppliers"][key]
        prefix = f"suppliers.{key}"
        fields(rec, supplier_fields, supplier_fields, prefix)
        integer(f"{prefix}.lead", rec["lead"], 1, 14)
        number(f"{prefix}.factor", rec["factor"], 1)
        number(f"{prefix}.on_time", rec["on_time"], 0, 1)
        number(f"{prefix}.capacity_share", rec["capacity_share"], 0)


def main():
    ap = argparse.ArgumentParser(description="ResiliStock 采购库存对照实验")
    ap.add_argument("--source", choices=["demo","uci"], default="demo")
    ap.add_argument("--input", type=Path, default=ROOT/"data/raw/online_retail_II.xlsx")
    ap.add_argument("--config", type=Path, default=ROOT/"config/base.json")
    ap.add_argument("--budgets", type=float, nargs="+", default=[.75])
    ap.add_argument("--scenes", choices=list(SCENES), nargs="+", default=list(SCENES))
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--solver", choices=["scipy","pulp"], default="scipy")
    ap.add_argument("--skus", type=int)
    ap.add_argument("--forecast-set", choices=["basic","extended"],
                    help="basic 使用 MA28、SES，extended 另含 Croston、SBA。默认 demo 用 basic，uci 用 extended。")
    ap.add_argument("--service-target", type=float, help="P3 规划期满足率目标，0 至 1")
    ap.add_argument("--service-penalty", type=float, help="超额缺货影子价格，英镑/件")
    ap.add_argument("--a-service-penalty", type=float,
                    help="P3 仅对 A 类超额缺货追加的影子价格，英镑/件，默认 0，与全品类项相加")
    ap.add_argument("--split-bc",action="store_true",help="为 P3 增加 B 和 C 同时下单的候选")
    ap.add_argument("--demand-visibility", choices=DEMAND_MODES,
                    help="完整请求（默认）、仅已售件数或用库存状态修正销量。")
    ap.add_argument("--a-priority", action="store_true",
                    help="P3 先最小化 A 类超目标缺货，再优化规划成本。")
    ap.add_argument("--eta-visibility", choices=["confirmed", "promised"],
                    help="confirmed 按既有假设可观察已下单的确定到货日；promised 只观察承诺日与收货状态。")
    ap.add_argument("--name", help="结果子目录名称，不会改写既有批次")
    args = ap.parse_args()
    try:
        cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
        if not isinstance(cfg, dict):
            raise ValueError("配置必须是 JSON 对象。")
        for key in ("forecast_set", "service_target", "service_penalty", "a_service_penalty", "demand_visibility", "eta_visibility"):
            if getattr(args, key) is not None:
                cfg[key] = getattr(args, key)
        if args.a_priority:
            cfg["a_priority"] = True
        if args.split_bc:
            cfg["split_bc"] = True
        if args.skus is not None:
            cfg["n_sku"] = args.skus
        if (args.reps < 1 or args.workers < 1
                or not all(0 <= x <= 5 for x in args.budgets)):
            raise ValueError("请核对重复次数、并发数和预算系数（0 至 5）。")
        validate_config(cfg, args.reps)
    except (OSError, UnicodeError, ValueError) as exc:
        ap.error(f"配置无效：{exc}")
    name = args.name or args.source + datetime.now().strftime("-%Y%m%d-%H%M%S-%f")
    if Path(name).name != name or name in ("", ".", "..") or "/" in name or chr(92) in name:
        ap.error("--name 只能填一个新的子目录名。")
    out = ROOT / "results" / name
    if out.exists():
        ap.error("结果目录已存在。换一个 --name 或省略该参数即可。")
    if args.source == "uci" and not args.input.is_file():
        ap.error(f"缺少 {args.input}，请放入原始工作簿或设置 --input。")
    try:
        out.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        ap.error(f"不能创建新批次目录：{exc}")
    complete = False
    error = None
    try:
        compute(out, cfg, args.source, args.input, sorted(set(args.budgets)),
                sorted(set(args.scenes)), args.reps, args.solver, args.workers)
        from src.publish import publish
        publish(out)
        complete = True
    except (ValueError, OSError, RuntimeError) as exc:
        error = str(exc)
    finally:
        if not complete:
            # 仅清理刚由本次运行独占创建的目录，不触碰已有批次。
            try:
                shutil.rmtree(out)
            except OSError as exc:
                print(f"未能清理未完成批次 {out}：{exc}", file=sys.stderr)
    if error is not None:
        ap.error(f"实验失败：{error}")
    print("已完成。结果在", out, flush=True)


if __name__ == "__main__":
    main()
