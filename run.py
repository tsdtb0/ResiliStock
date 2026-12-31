"""从项目根目录运行 python run.py。缺省只做一个很小的离线演示。"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import json
from datetime import datetime
from pathlib import Path
from src.experiment import ROOT, compute, SCENES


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
    ap.add_argument("--split-bc",action="store_true",help="为 P3 增加 B 和 C 同时下单的候选")
    ap.add_argument("--eta-visibility", choices=["confirmed", "promised"],
                    help="confirmed 按既有假设可观察已下单的确定到货日；promised 只观察承诺日与收货状态。")
    ap.add_argument("--name", help="结果子目录名称，不会改写既有批次")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    for key in ("forecast_set", "service_target", "service_penalty", "eta_visibility"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if not (0 <= cfg.get("service_target", .9) <= 1 and
            0 <= cfg.get("service_penalty", 0) < float("inf")):
        ap.error("服务目标必须在 0 至 1 之间，影子价格必须是有限非负数。")
    if cfg.get("eta_visibility", "confirmed") not in ("confirmed", "promised"):
        ap.error("ETA 可见性必须为 confirmed 或 promised。")
    if args.split_bc:
        cfg["split_bc"] = True
    if args.skus is not None:
        cfg["n_sku"] = args.skus
    if not (1 <= cfg["n_sku"] <= 500 and args.reps >= 1 and args.workers >= 1
            and all(0 <= x <= 5 for x in args.budgets)):
        ap.error("请核对商品数、重复次数、并发数和预算系数（0 至 5）。")
    if not (0 < cfg["cost_share"] <= 1 and cfg["loss_factor"] >= 0 and cfg["holding_rate"] >= 0
            and 0 < cfg["recovery_target"] <= 1 and cfg["event_offset"] >= 0
            and cfg["event_days"] > 0 and cfg["planning_draws"] > 0 and cfg["starting_days"] >= 0
            and 0 <= cfg["mip_gap"] <= .1 and cfg["min_active_days"] > 0):
        ap.error("配置文件中的比例或期间设置无效")
    if set(cfg["suppliers"]) != set("ABC"):
        ap.error("供应商配置必须且只能包含 A、B、C。")
    for s in "ABC":
        rec = cfg["suppliers"][s]
        if not (isinstance(rec["lead"], int) and 1 <= rec["lead"] <= 14):
            ap.error("当前模型要求三家基准提前期均在 1 到 14 天。")
        if not (1 <= rec["factor"] and 0 <= rec["on_time"] <= 1 and rec["capacity_share"] >= 0):
            ap.error("供应商参数无效")
    name = args.name or args.source + datetime.now().strftime("-%Y%m%d-%H%M%S-%f")
    if Path(name).name != name or name in ("", ".", "..") or "/" in name or chr(92) in name:
        ap.error("--name 只能填一个新的子目录名。")
    out = ROOT / "results" / name
    if out.exists():
        ap.error("结果目录已存在。换一个 --name 或省略该参数即可。")
    if args.source == "uci" and not args.input.is_file():
        ap.error(f"缺少 {args.input}，请放入原始工作簿或设置 --input。")
    out.mkdir(parents=True)
    compute(out, cfg, args.source, args.input, sorted(set(args.budgets)),
            sorted(set(args.scenes)), args.reps, args.solver, args.workers)
    from src.publish import publish
    publish(out)
    print("已完成。结果在", out, flush=True)


if __name__ == "__main__":
    main()
