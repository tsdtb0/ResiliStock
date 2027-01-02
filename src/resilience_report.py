"""从逐种子归档复算冲击损失、持续恢复及策略配对差，不依赖原始工作簿。"""
import numpy as np
import pandas as pd

from .archive import check_audit, compare, read_json, verify_runs
from .download import SHA256
from .resilience_study import ARMS, PANELS, SCENES, arms, settings, LATE

KEY = ["panel", "scenario", "arm"]
EFFECTS = (("adjust_2", "sold_2"), ("adjust_3", "sold_3"), ("priority", "adjust_3"),
           ("adjust_3", "adjust_2"), ("priority", "adjust_2"))
METRICS = ("total_cost", "fill", "fill_a", "stable_28", "lost_through_28")


def reconcile(frame, seeds, examples):
    """历史归档跨平台复验。保留 P3 求解差异，所有实验效果均用本批的配对结果。"""
    keys = ["scenario", "policy", "seed"]
    fields = ["total_cost", "holding", "lost_margin", "premium", "spend", "filled", "fill",
              "fill_a", "avg_inventory", "stockout_days", "emergency", "ttr", "end_stock", "end_inbound"]
    differences = []
    for folder, group in (("frozen_cohort", ["fixed", "full_2", "full_3"]),
                          ("demand_visibility", ["sold_2", "sold_3"])):
        original = pd.read_csv(examples / folder / "runs.csv")
        part = frame[frame.panel.eq("frozen") & frame.arm.isin(group) & frame.scenario.ne("S0")]
        ref = original[original.seed.isin(seeds)]
        compare(folder, part, ref[keys + ["demand", "budget_ratio"]], keys)
        a, b = (f.set_index(keys).sort_index() for f in (part, ref))
        for field in fields:
            same = np.isclose(a[field], b[field], equal_nan=True, atol=1e-7, rtol=0)
            for idx in a.index[~same]:
                scene, policy, seed = idx
                if policy != "P3" or seed == seeds[0]:
                    raise ValueError(f"历史基准复核失败 {folder} {idx} {field}")
                differences.append([folder, scene, policy, seed, field, b.at[idx, field], a.at[idx, field]])
    return pd.DataFrame(differences, columns=["source", *keys, "metric", "archived", "replayed"])


def verify(frames, meta, examples):
    ref = read_json(examples / "frozen_cohort/run.json")
    seeds = meta["seeds"]
    base = ref["config"]
    if (meta["study"] != "resilience" or meta["source_sha256"] != SHA256
            or ref["source_sha256"] != SHA256 or meta["backend"] != "scipy"
            or meta["bootstrap"] != {"seed": 20261231, "reps": 10000}
            or meta["service_target"] != .9 or meta["scenes"] != list(SCENES)
            or meta["arms"] != {a: list(pair) for a, pair in ARMS.items()}
            or meta["panels"] != {p: list(settings(base, p)) for p in PANELS}
            or not 2 <= len(seeds) <= ref["repeats"]
            or seeds != list(range(base["seed"], base["seed"] + len(seeds)))):
        raise ValueError("研究参数、来源或种子不符")
    roster = frames["rosters"]
    n = base["n_sku"]
    if (roster.roster.value_counts().to_dict() != {k: n for k in ("frozen", "sample_1", "sample_2")}
            or roster.sku.nunique() != 3*n or not roster.reference_price.gt(0).all()):
        raise ValueError("商品组重叠或不完整")
    original = pd.read_csv(examples / "prior_year/products.csv", dtype={"sku": str})
    compare("冻结名单", roster[roster.roster == "frozen"], original[["sku", "reference_price"]], ["sku"])
    runs, audit = frames["runs"], frames["audit"]
    if set(runs.panel) != set(PANELS) or set(audit.panel) != set(PANELS):
        raise ValueError("缺少实验组")
    for panel in PANELS:
        cfg, ratio = settings(base, panel)
        panel_rows = runs[runs.panel == panel]
        checks = audit[audit.panel == panel]
        if (set(panel_rows.arm) != set(arms(panel))
                or set(checks.arm) != {a for a in arms(panel) if ARMS[a][0] == "P3"}
                or panel_rows.groupby("scenario").demand.nunique().ne(1).any()):
            raise ValueError("策略、审计分组或需求不一致")
        for arm in arms(panel):
            policy = ARMS[arm][0]
            verify_runs(panel_rows[panel_rows.arm == arm], [ratio], SCENES, seeds, [policy])
            if policy == "P3":
                check_audit(checks[checks.arm == arm])
        days = (pd.Timestamp(cfg["end"]) - pd.Timestamp(cfg["test"])).days + 1
        post = days - cfg["event_offset"] - cfg["event_days"]
        for k in ("stable_day", "stable_a_day"):
            x = panel_rows[k].dropna()
            if not (x.between(14, post) & x.mod(1).eq(0)).all():
                raise ValueError("持续恢复日不合法")
    normal = runs.scenario.eq("S0")
    if (runs.loc[normal, ["stable_day", "stable_a_day", "stable_14", "stable_28"]].notna().any().any()
            or not runs.event_fill.between(0, 1).all() or not runs.fill_a.between(0, 1).all()
            or not runs.lost_through_28.between(0, runs.demand - runs.filled).all()):
        raise ValueError("事件指标超界")
    for limit in (14, 28):
        event = runs[~normal]
        if not event[f"stable_{limit}"].eq(event.stable_day.le(limit)).all():
            raise ValueError("持续恢复比例与确认日不符")
    if not runs.recovery.eq(np.where(normal, "na", np.where(runs.ttr.isna(), "censored", "recovered"))).all():
        raise ValueError("首次恢复时间与状态不符")


def summary(runs):
    normal = runs.loc[runs.scenario == "S0"].set_index(["panel", "arm", "seed"])
    paired = runs.join(normal[["event_fill", "lost_through_28"]], on=["panel", "arm", "seed"],
                       rsuffix="_s0", validate="many_to_one")
    paired["event_drop_pp"] = 100 * (paired.event_fill_s0 - paired.event_fill)
    paired["extra_lost"] = paired.lost_through_28 - paired.lost_through_28_s0
    table = paired.groupby(KEY).agg(
        n=("seed", "size"), total_cost=("total_cost", "mean"), fill=("fill", "mean"),
        fill_a=("fill_a", "mean"), avg_inventory=("avg_inventory", "mean"),
        event_drop_pp=("event_drop_pp", "mean"), extra_lost=("extra_lost", "mean"),
        lost_through_28=("lost_through_28", "mean"), recovered=("ttr", "count"),
        stable_14=("stable_14", "mean"), stable_28=("stable_28", "mean"),
        stable=("stable_day", "count"), median_day=("stable_day", "median"),
        stable_a=("stable_a_day", "count"), median_a_day=("stable_a_day", "median")).reset_index()
    # 仅在相同情景下比较可实施策略，不把完整请求这一信息基准当作可选方案。
    table["frontier"] = False
    eligible = ~table.arm.str.startswith("full")
    for _, part in table[eligible].groupby(["panel", "scenario"]):
        x = part[["total_cost", "fill", "fill_a"]].to_numpy() * [-1, 1, 1]
        better = ((x[:, None] >= x).all(axis=2) & (x[:, None] > x).any(axis=2))
        table.loc[part.index, "frontier"] = ~better.any(axis=0)
    return table


def comparisons(runs, seeds):
    draws = np.random.default_rng(20261231).integers(len(seeds), size=(10000, len(seeds)))
    rows = []
    for (panel, scene), group in runs[runs.scenario != "S0"].groupby(["panel", "scenario"]):
        by_arm = {a: g.set_index("seed").loc[seeds] for a, g in group.groupby("arm")}
        for arm, reference in EFFECTS:
            for metric in METRICS:
                scale = 100 if metric in ("fill", "fill_a", "stable_28") else 1
                diff = (by_arm[arm][metric] - by_arm[reference][metric]).to_numpy() * scale
                low, high = np.quantile(diff[draws].mean(axis=1), [.025, .975])
                rows.append(dict(panel=panel, scenario=scene, arm=arm, reference=reference,
                                 metric=metric, n=len(diff), delta=diff.mean(), low=low, high=high))
    return pd.DataFrame(rows)


def process(folder, *, write=False):
    meta = read_json(folder / "study.json")
    frames = {name: pd.read_csv(folder / f"{name}.csv", dtype={"sku": str})
              for name in ("runs", "rosters", "audit")}
    examples = folder.parent if (folder.parent / "frozen_cohort/run.json").exists() else LATE.parent
    verify(frames, meta, examples)
    differences = reconcile(frames["runs"], meta["seeds"], examples)
    results = {"reconciliation": (differences, ["source", "scenario", "policy", "seed", "metric"]),
               "summary": (summary(frames["runs"]), KEY),
               "comparison": (comparisons(frames["runs"], meta["seeds"]), KEY + ["reference", "metric"])}
    for name, (frame, keys) in results.items():
        path = folder / f"{name}.csv"
        if write:
            frame.to_csv(path, index=False, float_format="%.8f")
        else:
            compare(name, pd.read_csv(path), frame, keys)
    changed = len(differences.drop_duplicates(["source", "scenario", "policy", "seed"]))
    print(f"{folder.name} · {len(frames['runs'])} 条回放 · 复算分组、恢复及配对结果，"
          f"与历史基准有差异的 P3 回放 {changed} 条，见 reconciliation.csv。")
