"""浏览器验收。只读取公开样例，生成五张页面截图并试跑合成数据。"""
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
            page.screenshot(path=DEST/"overview.png")
            for title, name in [("库存健康","inventory"),("供应商表现","suppliers"),("周采购单","plan")]:
                page.get_by_role("tab",name=title).click()
                page.wait_for_timeout(600)
                page.screenshot(path=DEST/(name+".png"))
            page.get_by_text("运行并保存到本地",exact=True).first.click()
            page.get_by_text("实验已生成",exact=True).first.wait_for(timeout=90000)
            assert not page.locator('[data-testid="stException"]').count()
            assert not errors, errors
            browser.close()
    finally:
        app.terminate()
        app.wait(timeout=15)


if __name__ == "__main__":
    check()
