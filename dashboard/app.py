"""读取 examples 和本地 results，所有新实验调用同一 run.py。"""
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
scenes = {"S0":"正常运营", "S1":"A 停接新单", "S2":"重点商品需求激增",
          "S3":"普通运输延迟", "S4":"复合风险"}
labels = {"P1":"固定目标", "P2":"动态补货", "P3":"协同优化"}
palette = {"P1":"#536b89", "P2":"#be6c30", "P3":"#008370"}

WORKBOOK = Path("data/raw/online_retail_II.xlsx")
UCI_HELP = (
    "未找到 UCI 工作簿。请在项目根目录运行 `python -m src.download`，"
    "或将文件放在 `data/raw/online_retail_II.xlsx`。已发布的样例仍可查看。"
)
SKU_COUNTS = (3, 10, 30)
ETA_MODES = {"confirmed": "下单后确认到货日", "promised": "只见承诺日与收货状态"}
DEMAND_MODES = {"requests": "完整历史请求（含未履约）", "fulfilled_only": "只见本策略已售件数",
                "stockout_adjusted": "销量与库存修正"}


def run_experiment(source, skus, ratio, risk, reps, target, penalty, split,
                   eta_visibility="confirmed", *, a_penalty=0.0, demand_visibility="requests",
                   a_priority=False):
    """返回新批次目录和错误提示。提交时重新检查工作簿，不依赖界面状态。"""
    if (any(type(v) not in (int, float) or not np.isfinite(v) for v in (target, penalty, a_penalty))
            or not 0 <= target <= 100
            or min(penalty, a_penalty) < 0):
        return None, "请检查服务目标（0 至 100%）和两项影子价格（非负有限数值）。"
    if demand_visibility not in DEMAND_MODES:
        return None, "请检查需求观测模式。"
    if source == "uci" and not (root / WORKBOOK).is_file():
        return None, UCI_HELP
    name = "whatif-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    args = [sys.executable, str(root / "run.py"), "--source", source, "--skus", str(skus),
            "--reps", str(reps), "--budgets", str(ratio / 100), "--scenes", risk, "--name", name,
            "--eta-visibility", eta_visibility,
            "--service-target", str(target / 100), "--service-penalty", str(penalty)]
    if demand_visibility != "requests":
        args.extend(["--demand-visibility", demand_visibility])
    if a_penalty:
        args.extend(["--a-service-penalty", str(a_penalty)])
    if a_priority:
        args.append("--a-priority")
    if split:
        args.append("--split-bc")
    try:
        result = subprocess.run(args, cwd=root, capture_output=True, text=True, errors="replace")
    except OSError as exc:
        return None, f"无法启动实验程序，{exc}"
    if result.returncode:
        message = (result.stderr or "").strip() or (result.stdout or "").strip() or "程序没有返回错误说明。"
        return None, f"实验失败（退出码 {result.returncode}）\n\n{message[-1200:]}"
    return root / "results" / name, None


def service_summary(cfg):
    base = cfg.get("service_penalty", 0)
    extra = cfg.get("a_service_penalty", 0)
    target = cfg.get("service_target", .9)
    if not (base or extra or cfg.get("a_priority")):
        return "本批 P3 · 服务保护关闭"
    note = "仅影响选单，不保证实际满足率。" if target else "目标为 0，影子价格不生效。"
    mode = "A 类优先 · " if cfg.get("a_priority") else ""
    return (f"本批 P3 · {mode}目标 {target:.0%} · 全品类 £{base:.2f}/件 · A 类附加 £{extra:.2f}/件"
            f" · A 类合计 £{base + extra:.2f}/件。{note}")


def protection_table(folder, window, scene):
    """对齐两个归档的原 P3，避免把主回测的不同商品组混入对照。"""
    frozen = pd.read_csv(folder / "frozen_cohort/comparison.csv")
    variants = pd.read_csv(folder / "a_service/comparison.csv")
    original = frozen.loc[frozen["scenario"].eq(scene) & frozen["comparison"].isin(labels)]
    extra = variants.loc[variants["scenario"].eq(scene) & variants["window"].eq(window)
                         & variants["baseline"].eq("P3")]
    metrics = ["total_cost", "fill", "fill_a"]
    if not original["n_pairs"].eq(30).all() or not extra["n_pairs"].eq(30).all():
        raise ValueError("配对数量不符")
    base = original.pivot(index="comparison", columns="metric", values=window).loc[list(labels), metrics]
    prices = extra.pivot(index="a_service_penalty", columns="metric",
                         values=["protected", "original", "delta"]).loc[[.5, 2.]]
    values = prices["protected"][metrics]
    change = prices["delta"][metrics]
    if (not np.isfinite(base.to_numpy()).all() or not np.isfinite(values.to_numpy()).all()
            or not np.allclose(prices["original"][metrics], base.loc["P3"], rtol=0, atol=1e-6)
            or not np.allclose(values - base.loc["P3"], change, rtol=0, atol=1e-6)):
        raise ValueError("归档中的基准或配对差不一致")

    def row(name, values, diff=None):
        cells = [f"£{values.total_cost:,.2f}", f"{values.fill:.2f}%", f"{values.fill_a:.2f}%"]
        if diff is not None:
            cells = [f"{value} ({delta:+.2f})" for value, delta in zip(cells, diff)]
        return [name, *cells]

    rows = [row(f"{p} {labels[p]}", base.loc[p]) for p in labels]
    rows += [row(f"P3 + £{price:.2f}/件", values.loc[price], change.loc[price]) for price in values.index]
    return pd.DataFrame(rows, columns=["策略", "相关成本", "整体满足率", "A 类满足率"]).set_index("策略")


def show_protection(st):
    st.caption("固定早期选出的 30 种商品，每组 30 个配对种子。周预算 75%，规划目标 90%，"
               "全品类影子价格为零。此处独立于上方批次和筛选。")
    left, right = st.columns(2)
    window = left.radio("测试期", ["late", "early"], horizontal=True,
                        format_func={"early": "2010 年 8–11 月", "late": "2011 年 8–11 月"}.get)
    scene = right.radio("历史冲击", ["S1", "S4"], horizontal=True,
                        format_func={"S1": "S1 供应商 A 停接新单", "S4": "S4 复合冲击"}.get)
    try:
        table = protection_table(root / "examples", window, scene)
    except (OSError, KeyError, TypeError, ValueError):
        st.info("历史对照暂不可用。请核对 examples 下 frozen_cohort 和 a_service 的 comparison.csv。"
                "仍可查看当前批次或运行新实验。")
        return
    st.table(table)
    st.caption("加价行括号内是相对原 P3 的变化。成本按英镑计，正值表示多花。满足率按百分点计，正值表示改善。"
               "两期均已用于研究，结果仅反映这家零售商历史销量下的供货模拟，不能推断通用最优价格。")


def read_slice(folder, name, scene, budget, policy=None):
    try:
        df = pd.read_csv(folder / (name + ".csv"), dtype={"sku": str})
    except pd.errors.EmptyDataError:
        if name not in ("orders", "weeks", "performance"):
            raise
        return pd.DataFrame()
    if df.empty:
        return df
    keep = (df.scenario == scene) & ((df.budget_ratio - budget).abs() < 1e-8)
    if policy is not None:
        keep &= df.policy == policy
    return df.loc[keep]


def capacity_table(week):
    rows = []
    for key in "abc":
        used, cap = week.get(key), week.get("cap_" + key)
        if pd.isna(used) or pd.isna(cap):
            rows.append((key.upper(), "—", "—", "—"))
        else:
            rows.append((key.upper(), int(cap), int(used), int(cap - used)))
    return pd.DataFrame(rows, columns=["供应商", "供货上限（件）", "采购量（件）", "剩余产能（件）"])


def weekly_orders(folder, orders, week, source):
    """只给订单行补充当前批次的商品属性，拆单保留多行。"""
    if orders.empty:
        return orders.copy()
    lines = orders.loc[orders.date == week.date].copy()
    if lines.empty:
        return lines
    products = folder / "products.csv"
    if products.is_file():
        items = pd.read_csv(products, dtype={"sku": str})
        fields = [k for k in ("abc", "xyz") if k in items and k not in lines]
        if fields and "sku" in items:
            lines = lines.merge(items[["sku", *fields]], on="sku", how="left", validate="many_to_one")
    for key in ("scenario", "budget_ratio", "policy", "date", "seed", "budget"):
        if key in week:
            lines[key] = week[key]
    lines["source"] = source
    return lines


def show_plan(st, folder, meta, weeks, orders):
    if weeks.empty:
        st.info("当前筛选没有周计划记录，无法判断采购量或需求。")
        return
    choices = sorted(weeks.date.unique())
    start = meta["event_start"]
    date = st.selectbox("采购周", choices, index=choices.index(start) if start in choices else 0)
    week = weeks.loc[weeks.date == date].iloc[0]
    st.write(f"当周预算 £{week.budget:,.2f}，采购 £{week.spent:,.2f}，剩余 £{week.free:,.2f}。")
    st.table(capacity_table(week))
    lines = weekly_orders(folder, orders, week, meta["source"])
    if lines.empty:
        if week.spent > 0:
            st.warning("本周已发生采购支出，但缺少对应的订单行，请核对批次数据。")
        else:
            reason = "当周预算为零。" if week.budget == 0 else ""
            st.info(reason + "本周无新增采购，仍可能有需求。请核对在手库存、在途和缺货情况。")
        return
    cfg = meta.get("config", {})
    lines["demand_visibility"] = cfg.get("demand_visibility", "requests")
    lines["eta_visibility"] = cfg.get("eta_visibility", "confirmed")
    lines["service_target"] = cfg.get("service_target", .9)
    lines["service_penalty"] = cfg.get("service_penalty", 0.)
    lines["a_service_penalty"] = cfg.get("a_service_penalty", 0.)
    lines["a_priority"] = cfg.get("a_priority", False)
    lines["seed"] = meta["detail_seed"]
    st.subheader("SKU 采购决策")
    st.caption("每行对应一种商品和一个供货渠道。库存与在途取自下单前，拆单时请勿重复加总。模拟到货日仅供事后复盘。")
    headings = {
        "sku": "SKU", "abc": "ABC", "xyz": "XYZ", "forecast": "日预测（件）",
        "stock": "在手", "inbound": "在途", "supplier": "供应商", "units": "采购量",
        "unit_price": "单价（£）", "spend": "金额（£）", "eta": "模拟到货日",
    }
    columns = [field for field in headings if field in lines]
    st.dataframe(lines[columns].round({"forecast": 2}).rename(columns=headings), hide_index=True)
    filename = (f"weekly_plan_{meta['source']}_{week.scenario}_{week.budget_ratio:.0%}_"
                f"{week.policy}_{date}_{meta['detail_seed']}.csv")
    st.download_button("导出当周采购清单", lines.to_csv(index=False).encode("utf-8-sig"),
                       filename, "text/csv")


PANELS = {"frozen": "冻结名单 · 75%", "sample_1": "新商品组一 · 75%", "sample_2": "新商品组二 · 75%",
          "spring": "春季窗口 · 75%", "budget_50": "紧预算 · 50%", "budget_100": "全预算 · 100%",
          "supply": "B 渠道涨价与延迟 · 75%"}
ARMS = {"fixed": "P1 固定目标", "sold_2": "P2 仅已售", "sold_3": "P3 仅已售",
        "adjust_2": "P2 库存修正", "adjust_3": "P3 库存修正", "priority": "P3 修正 + A 类优先"}


def resilience_table(path, panel, scene):
    """只比较能够用成交与库存信息运行的策略。"""
    table = pd.read_csv(path)
    sub = table[(table.panel == panel) & (table.scenario == scene)]
    rows = sub.set_index("arm", verify_integrity=True).loc[list(ARMS)]
    if (not rows.n.eq(30).all() or not rows["fill"].between(0, 1).all()
            or not rows.fill_a.between(0, 1).all() or not np.isfinite(rows.total_cost).all()):
        raise ValueError("历史对照不完整")
    return rows.rename(index=ARMS)


def show_resilience(st, path):
    st.caption("独立于上方批次。每组 30 个配对种子，使用同一家零售商的历史销量。采购与冲击均为模拟。")
    left, right = st.columns(2)
    panel = left.selectbox("复验条件", list(PANELS), format_func=PANELS.get)
    scene = right.radio("供货冲击", ["S1", "S4"], index=1, horizontal=True, format_func=scenes.get)
    try:
        rows = resilience_table(path, panel, scene)
    except (OSError, KeyError, ValueError, TypeError):
        st.info("缺少完整的持续恢复对照，请核对 examples/resilience/summary.csv。")
        return
    min_a = st.slider("A 类平均满足率下限（%）", 0, 100, 85)
    min_all = st.slider("整体平均满足率下限（%）", 0, 100, 60)
    feasible = rows[(rows.fill_a >= min_a / 100) & (rows["fill"] >= min_all / 100)]
    if feasible.empty:
        st.warning("六种方案均未同时达到两个下限。")
    else:
        best = feasible.sort_values("total_cost").iloc[0]
        st.write(f"满足两个下限的方案中，**{best.name}** 平均相关成本最低，约 £{best.total_cost:,.2f}。")
    view = pd.DataFrame(index=rows.index)
    view["成本 £"] = rows.total_cost.map("{:,.2f}".format)
    view["整体"] = rows["fill"].map("{:.2%}".format)
    view["A 类"] = rows.fill_a.map("{:.2%}".format)
    view["首次达标"] = rows.recovered.astype(str) + "/30"
    view["持续达标"] = rows.stable.astype(str) + "/30"
    view["28 天内持续"] = rows.stable_28.map("{:.1%}".format)
    view["前沿"] = rows.frontier.map({True: "是", False: "—"})
    st.table(view.rename_axis("策略"))
    st.caption("持续达标要求冲击后连续两个完整七日段各达到 95%。前沿上的方案无法在不牺牲另两项的条件下"
               "进一步降低平均成本或提高任一满足率。筛选只比较历史均值，无法保证未来履约。")


RETAIL_ARMS = {**ARMS, "case_priority": "P3 修正 + 零售商重点优先"}
RETAIL_PANELS = {"pack": "规定倍数 · 75%", "unit": "放宽为按件 · 75%",
                 "budget_50": "规定倍数 · 50%", "budget_100": "规定倍数 · 100%",
                 "storage_half": "规定倍数 · 仓储费减半", "storage_double": "规定倍数 · 仓储费加倍",
                 "confirmed": "规定倍数 · 下单后确认到货日"}


def retail_table(path, panel, scene):
    data = pd.read_csv(path)
    rows = data[(data.panel == panel) & (data.scenario == scene)]
    rows = rows.set_index("arm", verify_integrity=True).loc[list(RETAIL_ARMS)]
    rates = rows[["fill", "fill_case", "fill_other", "priority_empty", "nonmultiple_share"]]
    if (not rows.n.eq(30).all() or not np.isfinite(rows.total_cost).all()
            or not ((rates >= 0) & (rates <= 1)).all().all()
            or (panel != "unit" and rows.nonmultiple.ne(0).any())):
        raise ValueError("独立复验数据不完整或整批订单违规")
    return rows


def show_retail(st, path):
    st.caption("独立的 2019 年 8–11 月销量，69 种按件商品，每组 30 个配对种子。"
               "关账时重点商品库存为零的商品日计入空架率。采购、交期和中断均为模拟。")
    panel = st.selectbox("订货条件", list(RETAIL_PANELS), format_func=RETAIL_PANELS.get)
    if panel in ("pack", "unit"):
        scene = st.radio("零售复验情景", ["S4", "S1", "S0"], horizontal=True, format_func=scenes.get)
    else:
        scene = "S4"
        st.caption("敏感性对照只覆盖复合风险，未注明的预算为 75%。")
    try:
        rows = retail_table(path, panel, scene)
    except (OSError, KeyError, TypeError, ValueError):
        st.info("独立复验缺失或数据异常，请核对 examples/kaufland/summary.csv。")
        return
    rates = rows[["fill_case", "fill_other"]]
    diff = rates.loc["case_priority"] - rates.loc["priority"]
    st.caption(f"即使允许按件采购、最低价立即到货，仅周预算与期初库存就把整体满足率"
               f"限制在 {rows.fill_ceiling.iloc[0]:.2%} 以内。实际还受交期、产能与商品结构限制。")
    st.write(f"优先对象从销量 A 类改为零售商指定的三种商品后，**重点商品满足率变化 "
             f"{100*diff.fill_case:+.2f} 个百分点**，其他商品变化 {100*diff.fill_other:+.2f} 个百分点。")
    view = pd.DataFrame(index=rows.index)
    for field, title in (("fill", "整体满足率"), ("fill_case", "重点满足率"), ("fill_other", "其他满足率"),
                         ("priority_empty", "重点空架率"), ("nonmultiple_share", "非整批订单行")):
        view[title] = rows[field].map("{:.2%}".format)
    view["成本点"] = rows.total_cost.map("{:,.2f}".format)
    st.table(view.rename(index=RETAIL_ARMS).rename_axis("策略"))
    st.caption("参考售价统一设为每件 1 点，成本点只在本组内比较。按件组仅用于估计放宽约束的影响。"
               "S4 的需求冲击仍施加在销量 A 类上。两种优先策略均以 90% 为规划目标，无法保证持续有货。")


def main():
    import plotly.express as px
    import streamlit as st

    st.set_page_config(page_title="ResiliStock · 采购决策",layout="wide")
    st.caption("RESILISTOCK　 /　INVENTORY & PROCUREMENT")
    st.title("采购与库存决策")
    st.caption("按周下单，按日回放。采购、库存和中断均为模拟。主实验金额以英镑计。")

    st.sidebar.subheader("新实验")
    source = st.sidebar.radio("输入", ["demo", "uci"], horizontal=True,
                              format_func=lambda x: "合成销售" if x == "demo" else "本地 UCI 工作簿")
    if source == "uci" and not (root / WORKBOOK).is_file():
        st.sidebar.info(UCI_HELP)
    with st.sidebar.form("new"):
        skus = st.selectbox("商品数（SKU）", SKU_COUNTS)
        ratio = st.slider("周预算占正常需求的比例（%）", 0, 150, 75, 5)
        risk = st.selectbox("实验情景", list(scenes), format_func=scenes.get)
        reps = st.selectbox("配对重复次数", [1, 3, 10, 30])
        visibility = st.selectbox("在途订单的到货信息", list(ETA_MODES), format_func=ETA_MODES.get)
        st.caption("默认下单后确认到货日。只见承诺日时，逾期未到的订单按已等待天数更新预计到货时间。")
        demand_visibility = st.selectbox("采购时可用的需求信息", list(DEMAND_MODES), format_func=DEMAND_MODES.get)
        st.caption("修正模式用此前 56 天有货日的平均销量估计售罄日需求。评价仍使用完整模拟请求。")
        target = st.slider("P3 规划期服务目标（%）", 0, 100, 90, 5)
        penalty = st.number_input("全品类影子价格（£/件）", 0.0, 100.0, 0.0, .5)
        a_penalty = st.number_input("A 类商品附加价（£/件）", 0.0, 100.0, 0.0, .5)
        priority = st.checkbox("A 类优先选单", help="先尽量减少 A 类超出允许范围的预计缺货量，再优化规划成本。")
        st.caption("未选优先且两项价格均为 0 时，P3 服务目标不生效。影子价格只影响选单，不保证实际履约。")
        split = st.checkbox("允许 B+C 拆单候选")
        run = st.form_submit_button("运行并保存到本地")
    if run:
        with st.spinner("正在检查输入并回放三种采购策略"):
            batch, error = run_experiment(source, skus, ratio, risk, reps, target, penalty, split,
                                          visibility, a_penalty=a_penalty, demand_visibility=demand_visibility,
                                          a_priority=priority)
        if error:
            st.error(error)
        else:
            st.session_state["batch_path"] = str(batch)
            st.success(f"实验已生成 · {skus} SKU")

    required = ("dashboard.html","run.json","summary.csv","weeks.csv","orders.csv")
    folders = [p for area in ("examples","results") for p in (root/area).glob("*")
               if all((p/f).is_file() for f in required)]
    folders.sort(key=lambda p:(p != root/"examples"/"uci", -p.stat().st_mtime))
    if not folders:
        st.info("请先在左侧运行实验。")
        st.stop()
    folder = Path(st.sidebar.selectbox("查看批次",list(map(str,folders)),key="batch_path",
                                       format_func=lambda x:str(Path(x).relative_to(root))))
    meta = json.loads((folder/"run.json").read_text(encoding="utf-8"))
    cfg = meta["config"]
    kind = "UCI 历史销量代理需求" if meta["source"]=="uci" else "合成销量"
    st.caption(f"{kind}　·　{cfg['n_sku']} SKU　·　每组 {meta['repeats']} 次　·　{cfg['test']} 至 {cfg['end']}")
    st.caption("本批到货信息 · " + ETA_MODES[cfg.get("eta_visibility", "confirmed")])
    if cfg.get("demand_visibility") == "fulfilled_only":
        st.caption("测试期仅用本策略已售数量更新预测和规划，满足率按完整请求评价。")
    if cfg.get("demand_visibility") == "stockout_adjusted":
        st.caption("销量与库存修正已启用。预测和规划只用历史销量与库存状态，评价仍用完整模拟请求。")
    st.caption(service_summary(cfg))
    if cfg.get("split_bc"):
        st.info("本批允许 P3 同时从 B 和 C 采购。")
    a,b,c = st.columns(3)
    budgets = meta["budgets"]
    risks = meta["scenes"]
    budget = a.selectbox("查看预算比例",budgets,index=budgets.index(.75) if .75 in budgets else 0,
                         format_func=lambda x:f"{x:.0%}")
    scene = b.selectbox("查看情景",risks,index=risks.index("S1") if "S1" in risks else 0,
                        format_func=scenes.get)
    policy = c.selectbox("明细策略",list(labels),index=2,format_func=lambda x:f"{x} {labels[x]}")


    def view(name, detail=False):
        return read_slice(folder, name, scene, budget, policy if detail else None)


    report = view("summary")
    selected = report.set_index("policy").loc[policy]
    k = st.columns(4)
    k[0].metric("平均相关成本", f"£{selected.total_cost:,.0f}",f"£{selected.delta_cost:+,.0f} vs P1",delta_color="inverse")
    k[1].metric("整体满足率", f"{selected['fill']:.2%}",f"{selected.delta_fill_pp:+.2f} 个百分点")
    k[2].metric("A 类商品满足率",f"{selected.fill_a:.2%}")
    k[3].metric("平均库存金额",f"£{selected.avg_inventory:,.0f}")
    if meta["repeats"]==1:
        st.warning("单次试跑只用于检查流程，不能估计随机波动。")
    st.caption(f"下方商品、货源与采购明细使用首轮种子 {meta['detail_seed']}。")
    overview,stock,supplier,plan = st.tabs(["策略比较","库存健康","供应商表现","周采购单"])
    with overview:
        chart = px.scatter(report,x="total_cost",y="fill",color="policy",text="policy",
                           color_discrete_map=palette,hover_data=["fill_a","cost_p90","avg_inventory"],
                           labels={"policy":"策略","total_cost":"平均相关成本（£）","fill":"整体满足率"})
        chart.update_traces(marker_size=14,textposition="top center")
        chart.update_layout(yaxis_tickformat=".1%",height=340,margin=dict(t=30,b=35),showlegend=False)
        st.plotly_chart(chart)
        st.dataframe(report[["policy","n","total_cost","fill","fill_a","cost_p90","fill_p10","avg_inventory","recovered","censored"]],hide_index=True)
        st.caption("相关成本含持有费、缺货损失和采购溢价。恢复指事件结束后滚动七日满足率达到阈值，未恢复单列。")
        if scene != "S0" and "stable" in report:
            st.subheader("冲击后持续恢复")
            stable = report.set_index("policy")[["stable_14", "stable_28", "stable", "stable_a"]].copy()
            for col in ("stable_14", "stable_28"):
                stable[col] = stable[col].map(lambda x: "随访不足" if pd.isna(x) else f"{x:.1%}")
            stable.columns = ["14 天内", "28 天内", "全期达标次数", "A 类达标次数"]
            st.table(stable)
            st.caption(f"冲击结束后，连续两个完整七日段满足率均达到 {cfg['recovery_target']:.0%} 才确认恢复。")
        if (folder/"sensitivity.csv").is_file():
            with st.expander("固定对照实验 · S1 / 75% / P3（独立于上方筛选）"):
                check = pd.read_csv(folder/"sensitivity.csv")
                st.dataframe(check.groupby("variant")[["cost","fill","fill_a","delta_cost","delta_fill_pp"]].mean())
                st.caption("按基准毛利统一估值，影子价格仅参与选单。")
        if folder == root/"examples"/"uci":
            with st.expander("缺货修正与持续恢复 · 七组历史对照"):
                show_resilience(st, root / "examples/resilience/summary.csv")
            with st.expander("Kaufland 独立验证 · 整批采购与重点保供"):
                show_retail(st, root / "examples/kaufland/summary.csv")
            with st.expander("A 类服务保护 · 冻结名单的历史对照"):
                show_protection(st)
            with st.expander("跨情景复盘 · 全部预算与服务目标"):
                for name in ("budgets.svg", "service.svg"):
                    figure = root / "docs/figures" / name
                    if figure.is_file():
                        st.image(figure.read_text(encoding="utf-8"))
    with stock:
        if (folder/"health.csv").is_file():
            health = view("health",True).sort_values("lost",ascending=False)
            st.subheader("缺货件数最多的商品")
            top = health.head(10).iloc[::-1]
            bars = px.bar(top, y="sku", x="lost", orientation="h",color="abc",
                          color_discrete_map={"A":"#ae543b","B":"#2b827d","C":"#8194ac"},
                          labels={"sku":"商品","lost":"缺货件数","abc":"等级"})
            bars.update_yaxes(type="category",categoryorder="array",categoryarray=top.sku.tolist())
            st.plotly_chart(bars)
            st.dataframe(health[["sku","abc","xyz","demand","lost","stockout_days","fill","mean_value"]],hide_index=True)
        else:
            st.info("历史合成批次不含商品日汇总。请在左侧新建实验，或选择 examples/uci。")
    with supplier:
        if (folder/"performance.csv").is_file():
            performance = view("performance",True)
            if performance.empty:
                st.info("本策略没有新增采购，仍可能有需求。请在库存健康页查看缺货情况。")
            else:
                st.subheader("采购分配与交付")
                st.dataframe(performance[["supplier","lines","units","unit_share","spend","mean_lead","on_time","end_inbound"]],hide_index=True)
                st.caption("按件数加权。交期与准时率使用模拟到货日，含期末在途。已公告的 S3 延迟计入承诺交期。")
        else:
            st.info("请选择 examples/uci 或新建批次查看模拟供应商指标。")
    with plan:
        show_plan(st, folder, meta, view("weeks", True), view("orders", True))
    st.sidebar.download_button("保存离线复盘页", (folder/"dashboard.html").read_bytes(),
                               "dashboard.html", "text/html")


if __name__ == "__main__":
    main()
