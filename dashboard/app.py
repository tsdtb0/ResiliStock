"""读取 examples 和本地 results，所有新实验调用同一 run.py。"""
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

root = Path(__file__).resolve().parents[1]
scenes = {"S0":"正常运营", "S1":"A 停接新单", "S2":"重点商品需求激增",
          "S3":"普通运输延迟", "S4":"复合风险"}
labels = {"P1":"固定目标", "P2":"动态补货", "P3":"协同优化"}
palette = {"P1":"#536b89", "P2":"#be6c30", "P3":"#008370"}
st.set_page_config(page_title="ResiliStock · 采购决策",layout="wide")
st.caption("RESILISTOCK　 /　INVENTORY & PROCUREMENT")
st.title("采购与库存决策")
st.caption("按周下单，按日回放。采购、库存和中断均为模拟。金额以英镑计。")

with st.sidebar.form("new"):
    st.subheader("新实验")
    source = st.selectbox("输入", ["demo","uci"],
                          format_func=lambda x:"合成销售" if x=="demo" else "本地 UCI 工作簿")
    ratio = st.slider("周预算占正常需求的比例（%）",0,150,75,5)
    risk = st.selectbox("实验情景",list(scenes),format_func=scenes.get)
    reps = st.selectbox("配对重复次数",[1,3,10,30])
    target = st.slider("P3 规划期服务目标（%）",0,100,90,5)
    penalty = st.number_input("超额缺货影子价格（£/件，0 关闭）", 0.0, 100.0, 0.0, .5)
    split = st.checkbox("允许 B+C 拆单候选")
    run = st.form_submit_button("运行并保存到本地")
if run:
    name = "whatif-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    args = [sys.executable, str(root/"run.py"), "--source",source, "--reps",str(reps),
            "--budgets",str(ratio/100), "--scenes",risk, "--name",name,
            "--service-target",str(target/100), "--service-penalty",str(penalty)]
    if split:
        args.append("--split-bc")
    with st.spinner("正在回放三种采购策略"):
        result = subprocess.run(args, cwd=root, capture_output=True, text=True, errors="replace")
    if result.returncode:
        st.error(result.stderr[-1200:])
    else:
        st.session_state["batch_path"] = str(root/"results"/name)
        st.success("实验已生成")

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
if cfg.get("service_penalty"):
    st.info(f"P3 以 {cfg.get('service_target',.9):.0%} 为规划目标，影子价格 £{cfg['service_penalty']}/件。实际满足率可能低于目标。")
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
    df = pd.read_csv(folder/(name+".csv"),dtype={"sku":str})
    subset = df[(df.scenario==scene) & ((df.budget_ratio-budget).abs()<1e-8)]
    return subset[subset.policy==policy] if detail else subset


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
    if (folder/"sensitivity.csv").is_file():
        with st.expander("固定对照实验 · S1 / 75% / P3（独立于上方筛选）"):
            check = pd.read_csv(folder/"sensitivity.csv")
            st.dataframe(check.groupby("variant")[["cost","fill","fill_a","delta_cost","delta_fill_pp"]].mean())
            st.caption("按基准毛利统一估值，影子价格仅参与选单。")
    if folder == root/"examples"/"uci":
        with st.expander("跨情景复盘 · 全部预算与服务目标"):
            for name in ("budgets.svg", "service.svg"):
                st.image((root/"docs"/"figures"/name).read_text(encoding="utf-8"))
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
            st.info("本策略没有下单。")
        else:
            st.subheader("采购分配与交付")
            st.dataframe(performance[["supplier","lines","units","unit_share","spend","mean_lead","on_time","end_inbound"]],hide_index=True)
            st.caption("按件数加权。交期与准时率使用模拟到货日，含期末在途。已公告的 S3 延迟计入承诺交期。")
    else:
        st.info("请选择 examples/uci 或新建批次查看模拟供应商指标。")
with plan:
    weeks = view("weeks",True)
    choices = sorted(weeks.date.unique())
    week = st.selectbox("采购周",choices,index=choices.index(meta["event_start"]) if meta["event_start"] in choices else 0)
    w = weeks[weeks.date==week].iloc[0]
    st.write(f"当周预算 £{w.budget:,.2f}，采购 £{w.spent:,.2f}，剩余 £{w.free:,.2f}。")
    orders = view("orders",True)
    lines = orders[orders.date==week]
    st.dataframe(lines[["sku","supplier","units","unit_price","spend","eta","stock","inbound"]],hide_index=True)
    st.download_button("导出当周采购清单",lines.to_csv(index=False).encode("utf-8-sig"),"weekly_plan.csv","text/csv")
st.sidebar.download_button("保存离线复盘页",(folder/"dashboard.html").read_bytes(),"dashboard.html","text/html")
