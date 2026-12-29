"""选装的本地 Streamlit 实验台。所有计算由同一 run.py 完成。"""
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import json
import pandas as pd
import plotly.express as px
import streamlit as st

root = Path(__file__).resolve().parents[1]
scenes = {"S0":"正常运营","S1":"A 停接新单","S2":"重点商品需求激增",
          "S3":"普通运输延迟","S4":"复合风险"}
st.set_page_config(page_title="ResiliStock",layout="wide")
st.title("采购与库存实验台")
st.caption("筛选已有实验或运行新的预算假设。未选择 UCI 数据时，全程使用模拟销量与模拟供应。")
with st.sidebar.form("new"):
    st.subheader("新预算实验")
    source=st.selectbox("输入",["demo","uci"],format_func=lambda x:"合成销售" if x=="demo" else "本地 UCI 工作簿")
    ratio=st.slider("周预算占正常采购需求的比例（%）",0,150,75,5)
    risk=st.selectbox("实验情景",list(scenes),format_func=scenes.get)
    reps=st.selectbox("配对重复次数",[1,3,10,30])
    run=st.form_submit_button("运行并保存到本地")
if run:
    name="whatif-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    with st.spinner("正在计算三种采购策略"):
        result=subprocess.run([sys.executable,str(root/"run.py"),"--source",source,"--reps",str(reps),
                              "--budgets",str(ratio/100),"--scenes",risk,"--name",name],
                              cwd=root,capture_output=True,text=True,errors="replace")
    if result.returncode:
        st.error(result.stderr[-1200:])
    else:
        st.session_state["batch_path"]=str(root/"results"/name)
        st.success("实验已生成")
folders=sorted([p for folder in ("results","examples") for p in (root/folder).glob("*")
                 if (p/"dashboard.html").is_file() and (p/"summary.csv").is_file()],
               key=lambda p:p.stat().st_mtime, reverse=True)
if not folders:
    st.info("请先在左侧运行实验。")
    st.stop()
selected=st.sidebar.selectbox("查看批次",[str(p) for p in folders],key="batch_path",
                              format_func=lambda p:str(Path(p).relative_to(root)))
folder=Path(selected)
meta=json.loads((folder/"run.json").read_text(encoding="utf-8"))
st.caption(("全模拟数据" if meta["source"]=="demo" else "UCI 销量代理需求与模拟供应")
           + f"　{meta['config']['n_sku']} 个 SKU　每组 {meta['repeats']} 次　金额均为英镑")
a,b=st.columns(2)
budget=a.selectbox("查看预算比例",meta["budgets"],format_func=lambda x:f"{x:.0%}")
scene=b.selectbox("查看情景",meta["scenes"],format_func=scenes.get)
def view(name):
    df=pd.read_csv(folder/(name+".csv"),dtype={"sku":str})
    return df[(df.scenario==scene)&((df.budget_ratio-budget).abs()<1e-8)]
report=view("summary")
st.subheader("服务与成本")
chart=px.scatter(report,x="total_cost",y="fill",color="policy",
                 color_discrete_sequence=["#5d748d","#d48a36","#007b6a"],
                 hover_data=["fill_a","cost_p90","avg_inventory"],
                 labels={"policy":"策略","total_cost":"平均相关成本（£）","fill":"整体满足率"})
chart.update_traces(marker_size=15)
chart.update_layout(yaxis_tickformat=".0%",height=350)
st.plotly_chart(chart,use_container_width=True)
st.dataframe(report[["policy","n","total_cost","fill","fill_a","avg_inventory","premium",
                      "recovered","censored","delta_cost","delta_fill_pp"]],hide_index=True)
st.caption("P1 固定目标，P2 动态补货，P3 协同优化。满足率以 0 到 1 表示，delta_fill_pp 的单位为百分点。")
st.subheader("采购记录")
weeks=view("weeks")
policy=st.radio("策略",["P1","P2","P3"],index=2,horizontal=True)
week=st.selectbox("采购周",sorted(weeks.date.unique()))
amounts=weeks[(weeks.date==week)&(weeks.policy==policy)].iloc[0]
st.write(f"首轮种子 {meta['detail_seed']}，预算 £{amounts.budget:,.2f}，已用 £{amounts.spent:,.2f}，剩余 £{amounts.free:,.2f}。")
orders=view("orders")
lines=orders[(orders.policy==policy)&(orders.date==week)]
st.dataframe(lines[["sku","supplier","units","unit_price","spend","eta","stock","inbound"]],hide_index=True)
st.download_button("导出当周采购清单",lines.to_csv(index=False).encode("utf-8-sig"),"weekly_plan.csv","text/csv")
st.download_button("保存离线复盘页",(folder/"dashboard.html").read_bytes(),"dashboard.html","text/html")
