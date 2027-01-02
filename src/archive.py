"""核对公开样例的元数据、逐轮指标和衍生表。此模块不运行模拟或 SQL。"""
import json
from itertools import product

import numpy as np
import pandas as pd

from .download import SHA256
from .experiment import GROUP, KEY, paired_summary
from .window_study import POLICIES, compare_windows

ARCHIVES = ("demo", "split", "uci", "prior_year", "fixed_cohort", "frozen_cohort",
            "eta_sensitivity", "a_service", "demand_visibility", "resilience", "kaufland")
AUDITS = ("stock_flow", "weekly_limits", "invoice_total", "paired_demand",
          "candidate_count", "cost_identity")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_audit(frame):
    if (list(frame.columns[:2]) != ["item", "errors"] or len(frame) != len(AUDITS)
            or set(frame["item"]) != set(AUDITS)):
        raise ValueError("审计结果缺失、重复或格式错误，须包含指定的六项检查。")
    failed = frame.loc[~frame.errors.eq(0), "item"]
    if len(failed):
        raise ValueError(f"审计未通过，请核对错误项 {', '.join(failed)}。")


def compare(name, actual, expected, keys):
    """忽略行序。归档保留八位小数，比例转百分点后容许舍入差。"""
    try:
        a, b = (t.set_index(keys, verify_integrity=True).sort_index() for t in (actual, expected))
        # SQLite 的全空列读回为 None，聚合表用 NaN 表示同一个缺值。
        a = a[b.columns].mask(a[b.columns].isna(), np.nan)
        pd.testing.assert_frame_equal(a, b, check_dtype=False, check_exact=False,
                                      rtol=0, atol=1.1e-6)
    except (AssertionError, ValueError, KeyError) as exc:
        raise ValueError(f"{name} 与逐轮记录不一致，请核对 {keys} 和各列数值。") from exc


def verify_runs(runs, budgets, scenes, seeds, policies=POLICIES):
    keys = KEY + ["policy"]
    if len(runs) != len(budgets) * len(scenes) * len(seeds) * len(policies):
        raise ValueError("runs.csv 记录数与元数据不符，请核对完整策略组和种子。")
    expected = set(product(budgets, scenes, seeds, policies))
    if (not expected or len(runs) != len(expected)
            or set(runs[keys].itertuples(index=False, name=None)) != expected):
        raise ValueError("runs.csv 的预算、情景、种子与策略组合缺失、重复或与元数据不符。")
    cols = ["total_cost", "holding", "lost_margin", "premium", "spend", "demand", "filled"]
    if not np.isfinite(runs[cols].to_numpy()).all() or (runs[cols] < 0).any().any():
        raise ValueError("回放中的成本或数量无效。")
    if not np.allclose(runs.total_cost, runs.holding + runs.lost_margin + runs.premium,
                       rtol=0, atol=3e-8):
        raise ValueError("cost_identity 失败，相关成本与持有费、丢失毛利和采购溢价之和不符。")
    if (runs.groupby(KEY).demand.nunique().ne(1).any() or (runs.filled > runs.demand).any()
            or (runs[["demand", "filled"]] % 1 != 0).any().any()
            or not np.allclose(runs["fill"].astype(float), runs.filled / runs.demand.where(runs.demand > 0),
                               atol=1e-8, rtol=0, equal_nan=True)
            or not runs.fill_a.dropna().between(0, 1).all()):
        raise ValueError("需求配对、满足件数或满足率不一致。")


def check_batch(runs, meta, summary=None):
    if meta["source"] not in ("demo", "uci") or (meta["source"] == "uci" and meta["source_sha256"] != SHA256):
        raise ValueError("批次来源或 UCI 版本标记不符。")
    first = meta["config"]["seed"]
    seeds = range(first, first + meta["repeats"])
    if meta["detail_seed"] != first:
        raise ValueError("首轮明细种子与配置不符。")
    verify_runs(runs, meta["budgets"], meta["scenes"], seeds)
    derived = ["p1_cost", "p1_fill", "delta_cost", "delta_fill_pp", "both_better"]
    pairs, totals = paired_summary(runs.drop(columns=derived))
    compare("P1 配对差", runs, pairs[KEY + ["policy"] + derived], KEY + ["policy"])
    if summary is not None:
        compare("summary", summary, totals, GROUP)
    return seeds


def check_sensitivity(folder, runs):
    variants = ["base", "basic_forecast", "no_C", "loss_half", "loss_high", "service_90", "split_BC"]
    table = pd.read_csv(folder / "sensitivity.csv")
    ref = runs.query("scenario == 'S1' and budget_ratio == 0.75 and policy == 'P3'").set_index("seed")
    expected = pd.MultiIndex.from_product([variants, ref.index], names=["variant", "seed"])
    values = table.set_index(["variant", "seed"], verify_integrity=True)
    if len(values) != len(expected) or not expected.isin(values.index).all():
        raise ValueError("sensitivity.csv 缺少配对方案或种子。")
    base = values.loc["base"].rename(columns={"cost": "total_cost"})
    compare("sensitivity.csv 基准", base.reset_index(),
            ref[["total_cost", "fill", "fill_a"]].reset_index(), ["seed"])
    if (not np.allclose(table.cost - table.seed.map(ref.total_cost), table.delta_cost, rtol=0, atol=3e-8)
            or not np.allclose(100 * (table["fill"] - table.seed.map(ref["fill"])),
                               table.delta_fill_pp, rtol=0, atol=1.1e-6)):
        raise ValueError("sensitivity.csv 成本或满足率配对差不符。")


def check_eta(folder, runs, meta):
    metrics = ["total_cost", "fill", "fill_a", "avg_inventory", "spend", "end_stock", "end_inbound"]
    key = ["policy", "seed"]
    if set(runs.visibility) != {"confirmed", "promised"}:
        raise ValueError("ETA 可见性模式不完整。")
    for _, part in runs.groupby("visibility"):
        verify_runs(part, [meta["budget_ratio"]], [meta["scenario"]], meta["seeds"])
    a, b = (runs[runs.visibility == v].set_index(key).sort_index() for v in ("confirmed", "promised"))
    if not a.demand.equals(b.demand):
        raise ValueError("ETA 两组需求不同。")
    ref = pd.read_csv(folder.parent / "uci/runs.csv")
    ref = ref[(ref.scenario == meta["scenario"]) & ref.budget_ratio.eq(meta["budget_ratio"])]
    compare("ETA 原基准", ref[ref.seed.isin(meta["seeds"])], a[metrics].reset_index(), key)
    diff = b[metrics] - a[metrics]
    compare("paired_differences.csv", pd.read_csv(folder / "paired_differences.csv"),
            diff.reset_index(), key)
    stats = []
    rng = np.random.default_rng(meta["bootstrap"]["seed"])
    if meta["bootstrap"]["reps"] != 10000:
        raise ValueError("ETA 抽样次数与归档口径不符。")
    for policy in POLICIES:
        n = len(meta["seeds"])
        draws = rng.integers(0, n, (10000, n))
        for metric in metrics:
            scale = 100 if metric in ("fill", "fill_a") else 1
            x = diff.loc[policy, metric] * scale
            low, high = np.quantile(x.to_numpy()[draws].mean(axis=1), [.025, .975])
            stats.append(dict(policy=policy, metric=metric, n_pairs=len(x), ci95_low=low, ci95_high=high,
                              confirmed_mean=a.loc[policy, metric].mean() * scale,
                              promised_mean=b.loc[policy, metric].mean() * scale,
                              mean_delta=x.mean(), median_delta=x.median(),
                              p10_delta=x.quantile(.1), p90_delta=x.quantile(.9)))
    compare("ETA summary.csv", pd.read_csv(folder / "summary.csv"), pd.DataFrame(stats), ["policy", "metric"])


def check_service(folder, runs, meta, audit):
    from .a_service import paired, PRICES, SCENES, RATIO
    if (meta["a_service_penalties"] != list(PRICES) or meta["scenarios"] != list(SCENES)
            or meta["budget_ratio"] != RATIO or meta["service_target"] != .9 or meta["service_penalty"] != 0):
        raise ValueError("服务保护参数与发布方案不符。")
    pieces = []
    for window, ref in (("early", "prior_year"), ("late", "frozen_cohort")):
        original = pd.read_csv(folder.parent / ref / "runs.csv")
        for price in PRICES:
            def part(frame):
                return frame[frame.window.eq(window) & frame.a_service_penalty.eq(price)]
            check_audit(part(audit))
            group = part(runs)
            verify_runs(group, [RATIO], SCENES, meta["seeds"], ("P3",))
            stats = paired(group, original, meta["seeds"])
            pieces.append(stats.assign(window=window, a_service_penalty=price))
    if len(audit) != 24 or len(runs) != 8 * len(meta["seeds"]):
        raise ValueError("服务保护的审计或回放行数异常。")
    compare("服务保护 comparison.csv", pd.read_csv(folder / "comparison.csv"), pd.concat(pieces),
            ["window", "a_service_penalty", "scenario", "baseline", "metric"])


def check_windows(folder, runs, meta, audit):
    from .frozen_cohort import CONTRASTS, status_summary
    keys = ["scenario", "comparison", "metric"]
    if "windows" in meta:
        from .fixed_cohort import selection_changes
        for frame in (runs, audit):
            if set(frame.window) != {"early", "late"}:
                raise ValueError("固定商品组窗口不完整。")
        frames = []
        for key in ("early", "late"):
            check_audit(audit[audit.window == key])
            frames.append(runs[runs.window == key])
            seeds = check_batch(frames[-1], meta["windows"][key])
        stats = compare_windows(*frames, seeds)
        compare("selection_changes.csv", pd.read_csv(folder / "selection_changes.csv"),
                selection_changes(frames, seeds), ["window", *keys])
    else:
        check_audit(audit)
        seeds = check_batch(runs, meta)
        if "frozen_cohort" in meta:
            prior = pd.read_csv(folder.parent / "prior_year/runs.csv")
            stats = compare_windows(prior, runs, seeds, contrasts=CONTRASTS)
            groups = status_summary(runs, pd.read_csv(folder / "cohort.csv"))
            compare("status.csv", pd.read_csv(folder / "status.csv"), groups,
                    ["scenario", "policy", "training_status"])
        else:
            ref = pd.read_csv(folder.parent / "uci/runs.csv")
            stats = compare_windows(runs, ref, seeds)
    if "windows" in meta or "frozen_cohort" in meta:
        stats = stats.rename(columns=lambda s: s.replace("prior", "early").replace("published", "late"))
    compare("跨期 comparison.csv", pd.read_csv(folder / "comparison.csv"), stats, keys)


def check_visibility(folder, runs, meta, audit):
    from .demand_visibility import DYNAMIC, RATIO, SCENES, paired
    ref = folder.parent / "frozen_cohort"
    original = read_json(ref / "run.json")
    cfg = dict(original["config"], demand_visibility="fulfilled_only")
    seeds = range(cfg["seed"], cfg["seed"] + original["repeats"])
    if (meta["reference"] != "examples/frozen_cohort" or original["source_sha256"] != SHA256
            or original["config"].get("demand_visibility", "requests") != "requests"
            or meta["config"] != cfg or meta["scenarios"] != list(SCENES) or meta["budget_ratio"] != RATIO
            or meta["policies"] != list(DYNAMIC) or meta["seeds"] != list(seeds)
            or meta["detail_seed"] != seeds[0] or meta["backend"] != original["backend"]):
        raise ValueError("需求观测实验与原批次参数不匹配")
    check_audit(audit)
    verify_runs(runs, [RATIO], SCENES, seeds, DYNAMIC)
    expected = paired(runs, pd.read_csv(ref / "runs.csv"), seeds)
    compare("需求观测 comparison.csv", pd.read_csv(folder / "comparison.csv"), expected,
            ["scenario", "policy", "metric"])


def check_folder(folder):
    if folder.name == "kaufland" or (folder / "calibration.csv").exists():
        from .kaufland_report import process
        process(folder)
        return
    if folder.name == "resilience" or (folder / "rosters.csv").exists():
        from .resilience_report import process
        process(folder)
        return
    runs = pd.read_csv(folder / "runs.csv")
    study = (folder / "study.json").is_file()
    meta = read_json(folder / ("study.json" if study else "run.json"))
    if study and "windows" not in meta and meta["source_sha256"] != SHA256:
        raise ValueError("UCI 版本标记不符。")
    if "visibility" in runs and study:
        check_eta(folder, runs, meta)
        print(f"{folder.name} · {len(runs)} 条回放 · ETA 配对已复核，无 SQL 审计记录。")
        return
    audit = pd.read_csv(folder / "audit.csv")
    if "demand_visibility" in runs:
        check_visibility(folder, runs, meta, audit)
    elif "a_service_penalties" in meta:
        check_service(folder, runs, meta, audit)
    elif ("windows" in meta or "frozen_cohort" in meta or folder.name == "prior_year"
          or (folder / "comparison.csv").is_file()):
        check_windows(folder, runs, meta, audit)
    else:
        check_audit(audit)
        check_batch(runs, meta, pd.read_csv(folder / "summary.csv"))
        if folder.name == "uci":
            check_sensitivity(folder, runs)
    print(f"{folder.name} · {len(runs)} 条回放 · {len(audit)} 条已保存的审计记录均为零错误。")


def check_archive(folder):
    print("只读检查 CSV 和元数据的一致性，未重新执行 SQL 审计或仿真。")
    for path in ([folder / name for name in ARCHIVES] if folder.name == "examples" else [folder]):
        try:
            check_folder(path)
        except (ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
            raise ValueError(f"{path.name} 归档不完整或数据不符 · {exc}") from exc
    print("归档一致性检查通过。")
