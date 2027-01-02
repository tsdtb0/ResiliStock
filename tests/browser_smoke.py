"""浏览器验收。只读取公开样例，保存页面截图并试跑合成数据。"""
import csv
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results" / "screenshots"


def check():
    DEST.mkdir(parents=True, exist_ok=True)
    batch = ROOT/"examples"/"uci"
    with (batch/"summary.csv").open(encoding="utf-8-sig") as f:
        s1 = next(r for r in csv.DictReader(f) if r["scenario"]=="S1"
                  and float(r["budget_ratio"])==.75 and r["policy"]=="P3")
    app = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "dashboard/app.py",
                            "--server.headless=true", "--server.address=127.0.0.1",
                            "--server.port=8537", "--browser.gatherUsageStats=false"], cwd=ROOT)
    try:
        for _ in range(90):
            if app.poll() is not None:
                raise RuntimeError("Streamlit 未启动")
            try:
                with urlopen("http://127.0.0.1:8537/_stcore/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except OSError:
                time.sleep(.5)
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width":1440, "height":1040})
            errors = []
            page.on("pageerror", lambda error:errors.append(str(error)))
            page.goto((batch/"dashboard.html").as_uri())
            page.select_option("#scene","S1")
            page.select_option("#date","2011-08-29")
            assert f"{float(s1['fill']):.2%}" in page.locator("#stats").inner_text()
            page.screenshot(path=DEST/"offline.png",full_page=True)
            page.goto("http://127.0.0.1:8537")
            page.get_by_text("导出当周采购清单",exact=True).first.wait_for(state="attached",timeout=45000)
            page.locator('[data-testid="stPlotlyChart"]').first.wait_for()
            page.get_by_text("74.84%", exact=True).first.wait_for()
            page.get_by_text("P3 服务目标不生效", exact=False).first.wait_for()
            page.get_by_text("本批 P3 · 服务保护关闭", exact=True).first.wait_for()
            page.get_by_text("A 类服务保护 · 冻结名单的历史对照", exact=True).first.click()
            history = page.locator("table").filter(has_text="P2 动态补货").first
            history.get_by_text("£8,617.21 (+88.98)", exact=True).wait_for()
            assert "93.12%" in history.inner_text() and "82.61% (+8.69)" in history.inner_text()
            history.screenshot(path=DEST/"service.png")
            page.get_by_text("S4 复合冲击", exact=True).first.click()
            history.get_by_text("93.61%", exact=True).wait_for()
            page.get_by_text("2010 年 8–11 月", exact=True).first.click()
            history.get_by_text("61.64% (-1.68)", exact=True).wait_for()
            page.get_by_text("A 类服务保护 · 冻结名单的历史对照", exact=True).first.click()
            page.screenshot(path=DEST/"overview.png")
            section = page.get_by_text("缺货修正与持续恢复 · 七组历史对照", exact=True).first
            section.click()
            page.get_by_text("平均相关成本最低", exact=False).first.wait_for()
            page.get_by_text("23/30", exact=True).first.wait_for()
            section.click()
            retail = page.get_by_text("Kaufland 独立验证 · 整批采购与重点保供", exact=True)
            retail.click()
            table = page.locator("table").filter(has_text="零售商重点优先")
            table.get_by_text("重点空架率", exact=True).wait_for()
            assert "成本点" in table.inner_text() and "£" not in table.inner_text()
            with (ROOT / "examples/kaufland/summary.csv").open(encoding="utf-8-sig") as f:
                case = next(r for r in csv.DictReader(f) if r["panel"] == "pack"
                            and r["scenario"] == "S4" and r["arm"] == "case_priority")
            table.get_by_text(f"{float(case['fill_case']):.2%}", exact=True).first.wait_for()
            assert table.locator("tbody tr").count() == 7
            table.evaluate("node => node.scrollIntoView({block: 'center', behavior: 'instant'})")
            table.screenshot(path=DEST/"kaufland.png", animations="disabled")
            page.get_by_role("combobox", name="订货条件").click()
            page.get_by_role("option", name="放宽为按件 · 75%").click()
            table.get_by_text("92.40%", exact=True).first.wait_for()
            retail.click()
            for title, name in [("库存健康","inventory"),("供应商表现","suppliers"),("周采购单","plan")]:
                page.get_by_role("tab",name=title).click()
                page.wait_for_timeout(600)
                page.screenshot(path=DEST/(name+".png"))
            page.get_by_text("当周预算 £2,365.70，采购 £2,337.81，剩余 £27.89。", exact=True).wait_for()
            page.get_by_text("SKU 采购决策", exact=True).wait_for()
            with page.expect_download() as pending:
                page.get_by_text("导出当周采购清单", exact=True).first.click()
            download = pending.value
            with download.path().open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == 6 and sum(int(r["units"]) for r in rows) == 518
            assert round(sum(float(r["spend"]) for r in rows), 2) == 2337.81
            assert all((r["source"], r["scenario"], r["policy"], r["date"], r["seed"]) ==
                       ("uci", "S1", "P3", "2011-08-29", "20261229") for r in rows)
            assert all(float(r["budget_ratio"]) == .75 for r in rows)
            item = next(r for r in rows if r["sku"] == "22423")
            assert (item["abc"], item["xyz"], item["stock"], item["inbound"]) == ("A", "Y", "393", "152")

            submit = page.get_by_text("运行并保存到本地", exact=True).first
            if not (ROOT / "data/raw/online_retail_II.xlsx").is_file():
                sidebar = page.locator('[data-testid="stSidebar"]')
                sidebar.get_by_text("本地 UCI 工作簿", exact=True).click()
                page.get_by_text("python -m src.download", exact=True).first.wait_for()
                submit.click()
                page.locator('[data-testid="stMain"]').get_by_text("python -m src.download", exact=True).first.wait_for()
                # 表单提交会重绘页签。等明细挂载，再像使用者一样打开并检查该周。
                page.get_by_text("SKU 采购决策", exact=True).wait_for(state="attached")
                page.get_by_role("tab", name="周采购单").click()
                page.get_by_text("SKU 采购决策", exact=True).wait_for()
                page.get_by_text("当周预算 £2,365.70，采购 £2,337.81，剩余 £27.89。", exact=True).wait_for()
                page.get_by_text("导出当周采购清单", exact=True).first.wait_for()
                sidebar.get_by_text("合成销售", exact=True).click()
                page.get_by_text("python -m src.download", exact=True).first.wait_for(state="detached")
            page.get_by_role("combobox", name="采购时可用的需求信息").click()
            page.get_by_role("option", name="销量与库存修正").click()
            page.get_by_text("A 类优先选单", exact=True).first.click()
            extra = page.locator('[data-testid="stNumberInput"]').filter(has_text="A 类商品附加价").locator("input")
            assert float(extra.input_value()) == 0
            extra.fill("2")
            extra.press("Tab")
            submit.click()
            page.get_by_text("实验已生成 · 3 SKU", exact=True).first.wait_for(timeout=90000)
            page.get_by_text("合成销量　·　3 SKU", exact=False).first.wait_for()
            page.get_by_text("A 类合计 £2.00/件", exact=False).first.wait_for()
            page.get_by_text("销量与库存修正已启用", exact=False).first.wait_for()
            with page.expect_download() as offline:
                page.get_by_text("保存离线复盘页", exact=True).first.click()
            preview = browser.new_page()
            preview.set_content(offline.value.path().read_text(encoding="utf-8"))
            assert "A 类附加 £2.00/件" in preview.locator("#source").inner_text()
            assert "A 类优先" in preview.locator("#source").inner_text()
            assert "销量与库存修正" in preview.locator("#source").inner_text()
            preview.close()
            assert not page.locator('[data-testid="stException"]').count()
            assert not errors, errors
            browser.close()
    finally:
        app.terminate()
        app.wait(timeout=15)


if __name__ == "__main__":
    check()
