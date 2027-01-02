"""读完成的批次，生成离线 HTML 与可编辑的 Markdown 简报。"""
from pathlib import Path
from contextlib import closing
import json
import sqlite3
import pandas as pd
import numpy as np
from .simulation import SCENES, RULES

ROOT = Path(__file__).resolve().parents[1]


def write_report(out, meta, table, orders, opts):
    label = "合成数据实验" if meta["source"] == "demo" else "UCI 交易代理需求与模拟供应实验"
    cfg = meta["config"]
    if cfg.get("service_penalty", 0):
        label += f"，服务目标 {cfg.get('service_target', .9):.0%}，超额缺货影子价格 £{cfg['service_penalty']}/件"
    if cfg.get("a_service_penalty", 0):
        label += (f"，A 类在目标 {cfg.get('service_target', .9):.0%} 下额外计入"
                  f" £{cfg['a_service_penalty']}/件的选单影子价格（不计入实际成本）")
    if cfg.get("demand_visibility") == "fulfilled_only":
        label += "，测试期仅用本策略已售数量更新预测和规划，满足率按完整请求评价"
    if cfg.get("demand_visibility") == "stockout_adjusted":
        label += "，测试期依据销量与库存状态修正缺货日，满足率按完整请求评价"
    if cfg.get("a_priority"):
        label += f"，P3 优先减少 A 类超过允许范围的预计缺货量（目标 {cfg.get('service_target', .9):.0%}）"
    if cfg.get("eta_visibility", "confirmed") == "promised":
        label += "，采购时仅见承诺到货日，逾期按观测更新"
    if cfg.get("split_bc"):
        label += "，增设 B+C 拆单候选"
    chunks = [
        "# ResiliStock 采购决策复盘", "",
        f"**{label}**。单仓、{cfg['n_sku']} 种商品，测试期 {cfg['test']} 至 {cfg['end']}。"
        f"每个组合使用 {meta['repeats']} 组配对随机数，金额单位为英镑。",
        "", "三种策略共用需求与交付冲击。变化列以固定目标策略 P1 为基准，先逐个种子做差，再求平均。"
        "成本变化为负表示支出相关损失减少，满足率变化为正表示供货改善。相关成本仅含持有费、缺货损失和采购溢价。",
        "", "## 怎么读这批结果", ""]
    focus = min(meta["budgets"], key=lambda b: abs(b-.75))
    sub = table[(table.budget_ratio == focus) & (table.policy == "P3")]
    for r in sub.itertuples():
        if r.delta_cost < 0 and r.delta_fill_pp >= 0:
            decision = "该组均值下两项指标同向改善。进一步核对低分位供货表现。"
        elif r.delta_cost < 0:
            decision = "节省相关成本伴随供货损失。若有服务承诺，需要先审核能否接受缺口。"
        elif r.delta_fill_pp > 0:
            decision = "供货改善需要额外成本。建议估算新增满足一件需求的代价。"
        else:
            decision = "未观察到联合策略同时改善成本和满足率，保留基准并回查候选方案。"
        chunks.append(f"- **{focus:.0%} 预算，{SCENES[r.scenario]}**。P3 相对 P1 的平均相关成本变化为 "
                      f"£{r.delta_cost:+,.2f}，整体满足率变化为 {r.delta_fill_pp:+.2f} 个百分点。{decision}")
    chunks.extend(["", "## 各策略均值与尾部风险", "",
        "|预算|场景|策略|相关成本 £|成本 P90 £|满足率|满足率 P10|A 类满足率|库存金额 £|恢复次数 / 总数|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for r in table.itertuples():
        recovery = "不适用" if r.scenario=="S0" else f"{r.recovered}/{r.n}"
        chunks.append(f"|{r.budget_ratio:.0%}|{SCENES[r.scenario]}|{RULES[r.policy]}|"
                      f"{r.total_cost:,.0f}|{r.cost_p90:,.0f}|{r.fill:.2%}|{r.fill_p10:.2%}|"
                      f"{r.fill_a:.2%}|{r.avg_inventory:,.0f}|{recovery}|".replace("nan%", "无需求"))
    if "stable" in table and table.scenario.ne("S0").any():
        chunks.extend(["", "## 持续恢复", "",
                       "事件结束后，首次出现连续两个完整七日段均达标时确认恢复。期限内未达标计入分母，随访不足留空。", "",
                       "|预算|场景|策略|14 天内|28 天内|全期确认次数|A 类确认次数|",
                       "|---|---|---|---:|---:|---:|---:|"])
        for r in table[table.scenario != "S0"].itertuples():
            rates = ["—" if pd.isna(v) else f"{v:.1%}" for v in (r.stable_14, r.stable_28)]
            chunks.append(f"|{r.budget_ratio:.0%}|{r.scenario}|{r.policy}|{rates[0]}|{rates[1]}|"
                          f"{r.stable}/{r.n}|{r.stable_a}/{r.n}|")
    chosen = opts[(opts.selected == 1) & (opts.budget_ratio == focus) & (opts.spend > 0)]
    if len(chosen):
        pick = chosen.sort_values(["date","scenario","vs_skip"], ascending=[True,True,False]).iloc[0]
        chunks.extend(["", "## 从一笔采购复核决策", "",
            f"取种子 {meta['detail_seed']}、{focus:.0%} 预算下最早下单周、首个有采购的情景，"
            f"选预计减少损失最多的一项。{pick.date}，{pick.scenario}，商品 {pick.sku}，"
            f"在手 {pick.stock} 件，在途 {pick.inbound} 件。选择 A / B / C 各购 "
            f"{int(pick.a)} / {int(pick.b)} / {int(pick.c)} 件，采购支出 £{pick.spend:.2f}。"
            f"与当周不采购相比，模型预计未来 28 天规划成本变化 £{-pick.vs_skip:+.2f}。"
            "该值包含启用的服务惩罚。到货与缺货可在本地批次的 inventory.csv 中核对。"])
    chunks.extend(["", "## 适用边界与复核", "",
        f"- 周预算按训练期预计周采购额 £{meta['normal_spend']:,.2f} 乘预算比例计算。复合风险期间另降 20%。",
        f"- 模拟事件窗口为 {meta['event_start']} 至 {meta['event_last']}，正常情景除外。恢复指事件结束后滚动 7 日满足率首次达到 {cfg['recovery_target']:.0%}。未恢复的单独统计。",
        "- 结果仅对本次需求序列、初始化、供货及成本假设成立。重复试验反映交付时差和内部抽样变化，需求序列保持固定。分位数并非置信区间。",
        "- 采购溢价在下单时计入，期末仍在途的商品不在窗口内继续贡献销售。比较末期订单时请同时查看 runs.csv 中的 end_inbound 与 end_stock。",
        "- 打开 summary.csv 比较均值，runs.csv 检查配对差值，audit.csv 核对约束，run.json 记录参数和版本。单次结果只用于调试。" if meta["repeats"] == 1 else
        "- 打开 summary.csv 比较均值，runs.csv 检查配对差值，audit.csv 核对约束，run.json 记录参数和版本。"])
    if meta["source"] == "uci":
        chunks.extend(["", "数据来源为 Chen, D. (2012). [Online Retail II](https://doi.org/10.24432/C5CG6D), "
                       "UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。"
                       "筛选正向商品交易、合并日期、抽取 SKU 并按日汇总。销售仅代表已观察交易。"])
    (out/"report.md").write_text("\n".join(chunks)+"\n", encoding="utf-8")


def publish(out):
    out = Path(out)
    meta = json.loads((out/"run.json").read_text(encoding="utf-8"))
    with closing(sqlite3.connect(out/"resilistock.db")) as db:
        fetch = lambda sql: pd.read_sql_query(sql, db)
        summary = fetch("SELECT * FROM summary")
        weeks = fetch("SELECT * FROM weeks WHERE policy='P3' ORDER BY date")
        candidates = fetch("SELECT * FROM candidates WHERE selected=1 ORDER BY date, sku")
        orders = fetch("SELECT * FROM orders WHERE policy='P3'")
        trend = fetch("""SELECT budget_ratio,scenario,policy,date,sum(filled) f,sum(demand) d
                  FROM inventory GROUP BY budget_ratio, scenario, policy, date ORDER BY date""")
    write_report(out, meta, summary, orders, candidates)
    curves = []
    for (b,s,p), g in trend.groupby(["budget_ratio","scenario","policy"]):
        rolling = g.f.rolling(7).sum() / g.d.rolling(7).sum().replace(0, np.nan)
        curves.append(dict(b=b,s=s,p=p,v=json.loads(rolling.round(5).to_json(orient="values"))))
    payload = dict(meta=meta, scenarios=SCENES, policies=RULES, curves=curves,
                   summary=json.loads(summary.to_json(orient="records", double_precision=7)), weeks=[])
    grouped = candidates.groupby(["budget_ratio","scenario","date"])
    for w in weeks.itertuples():
        cs = grouped.get_group((w.budget_ratio, w.scenario, w.date)).sort_values("spend", ascending=False)
        cols = ["sku","stock","inbound","forecast","a","b","c","spend","vs_skip"]
        payload["weeks"].append(dict(date=w.date,b=w.budget_ratio,s=w.scenario,cap=w.budget,
            spent=w.spent, rows=json.loads(cs[cols].to_json(orient="values",double_precision=2))))
    # 数据只以 JSON 方式内联，文件在本地浏览器打开也能筛选。
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",",":")).replace("<", r"\u003c")
    template = (ROOT/"dashboard"/"report.html").read_text(encoding="utf-8")
    (out/"dashboard.html").write_text(template.replace("__DATA_JSON__", data), encoding="utf-8")


if __name__ == "__main__":
    import sys
    publish(sys.argv[1])
