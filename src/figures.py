"""由配对结果绘制两个可独立查看的 SVG 面板。"""
import argparse
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd

from .simulation import SCENES, RULES

INK, MUTED, TEAL, CLAY = "#122e42", "#496579", "#066f62", "#ab452c"


class Panel:
    def __init__(self, title, subtitle, height):
        self.height = height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 {height}" role="img">',
            f'<title>{escape(title)}</title>',
            '<g font-family="Inter,system-ui,Noto Sans CJK SC,Microsoft YaHei,sans-serif">']
        self.rect(0,0,1160,height,"#f5f8fa",18)
        self.text(36,42,"RESILISTOCK    /    UCI ONLINE RETAIL II",16,TEAL,700)
        self.text(1120,42,"30 SKU    /    30 组配对模拟",16,MUTED,500,"end")
        self.text(36,90,title,31,INK,700)
        self.text(36,126,subtitle,18,MUTED)

    def rect(self,x,y,w,h,fill,r=0):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>')

    def text(self,x,y,value,size=18,colour=INK,weight=400,anchor="start"):
        self.parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                          f'font-weight="{weight}" fill="{colour}">{escape(str(value))}</text>')

    def finish(self):
        return "\n".join(self.parts + ["</g></svg>",""])


def budget_panel(summary):
    tab = summary[summary.policy=="P3"].set_index(["scenario","budget_ratio"])
    p = Panel("哪些情景能同时降低成本、改善供货？",
              "P3 协同优化相对 P1 固定目标的变化　·　上行为相关成本，下行为满足率差值", 686)
    for j,b in enumerate((.5,.75,1.)):
        p.text(398+j*290,176,f"周预算 {b:.0%}",18,INK,700,"middle")
    for i,(key,label) in enumerate(SCENES.items()):
        top = 192+86*i
        p.text(37,top+44,label,19,INK,600)
        for j,b in enumerate((.5,.75,1.)):
            v = tab.loc[(key,b)]
            ok = v.delta_cost < 0 and v.delta_fill_pp >= 0
            colour = TEAL if ok else CLAY
            x = 258+j*290
            p.rect(x,top,280,76,"#dbf0eb" if ok else "#fbe7dd",10)
            p.text(x+140,top+31,f"£{v.delta_cost:+,.2f}",22,colour,700,"middle")
            p.text(x+140,top+59,f"{v.delta_fill_pp:+.2f} 个百分点",17,colour,500,"middle")
    p.text(37,658,"青色表示平均成本下降且满足率不降，橙色表示至少一项未改善。需求来自历史销量，供给与库存为模拟。",17,MUTED)
    return p.finish()


def service_panel(frame):
    if not frame.groupby("variant").size().eq(30).all():
        raise ValueError("服务面板需要每组 30 次回放。")
    means = frame.groupby("variant").mean(numeric_only=True)
    labels = {"base":"基准方案","basic_forecast":"只用 MA28 与 SES","no_C":"关闭应急供货",
              "loss_half":"缺货权重 × 0.5","loss_high":"缺货权重 × 1.5","split_BC":"允许 B+C 拆单","service_90":"服务软目标 90%"}
    p = Panel("应急采购与服务目标的代价",
              "A 停接新单 14 天　·　75% 预算　·　同一组随机数，只改变 P3 的一项设置", 648)
    for x,txt in [(38,"方案"),(340,"整体满足率"),(760,"A 类满足率"),(947,"相关成本"),(1110,"恢复次数")]:
        p.text(x,178,txt,17,MUTED,600,"start" if x<500 else "end")
    for i,(k,label) in enumerate(labels.items()):
        y = 194 + i*54
        v = means.loc[k]
        p.rect(28,y,1104,49,"#dcefe9" if k=="service_90" else "#ffffff",6)
        p.text(39,y+32,label,18,INK,600)
        p.rect(292,y+18,210,14,"#e3e9ee",5)
        p.rect(292,y+18,210*v["fill"],14,TEAL,5)
        for x,txt in [(597,f"{v['fill']:.2%}"),(760,f"{v.fill_a:.2%}"),
                      (947,f"£{v.cost:,.2f}"),(1110,f"{round(v.recovered*30)} / 30")]:
            p.text(x,y+32,txt,18,INK,600,"end")
    p.text(37,614,"所有方案用相同毛利估算缺货损失。恢复指事件结束后滚动七日满足率达到 95%，实际满足率不受硬性保证。",17,MUTED)
    return p.finish()


def figures(batch):
    import json
    meta = json.loads((batch/"run.json").read_text(encoding="utf-8"))
    if meta["source"] != "uci" or meta["repeats"] != 30 or meta["config"]["n_sku"] != 30:
        raise ValueError("面板仅适用于 30 种商品、30 次重复的 UCI 正式实验。")
    return {"budgets.svg":budget_panel(pd.read_csv(batch/"summary.csv")),
            "service.svg":service_panel(pd.read_csv(batch/"sensitivity.csv"))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    args = parser.parse_args()
    for name, svg in figures(args.batch).items():
        (args.batch/name).write_text(svg, encoding="utf-8")
