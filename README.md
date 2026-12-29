# ResiliStock

Inventory and procurement optimization under supply disruptions and budget constraints, using Python, SQL, and operations research.

**低价供应商停接新单 14 天，周预算只能覆盖正常采购需求的 75%，该优先补哪些货？** ResiliStock 模拟一家单仓零售商的采购决策。每周在三家供应商之间分配预算，每天跟踪到货、销售和缺货。

[采购案例](docs/案例复盘.md) · [完整模拟报告](examples/demo/report.md) · [模型假设](docs/业务与模型说明.md) · [验证与复现](docs/验证记录.md)

## 同一笔预算，三种选择

下表来自 **30 个 SKU、30 组配对模拟**。相关成本包括持有费、缺货损失和采购溢价，全部采购支出另受预算约束。

| 补货策略 | 相关成本 | 整体满足率 | A 类商品满足率 | 平均库存金额 |
| --- | ---: | ---: | ---: | ---: |
| P1 固定目标 | £33,455.77 | **70.77%** | 71.33% | £6,335.02 |
| P2 动态补货 | £32,562.63 | 64.48% | **80.32%** | £8,122.14 |
| P3 协同优化 | **£29,636.10** | 69.79% | 76.82% | **£5,058.65** |

如果整体满足率至少要达到 70%，只有 P1 的均值达标。P3 的平均相关成本比 P1 低 £3,819.67，整体满足率也低了 0.98 个百分点。70% 是演示用的决策门槛，以上结果仅适用于这组[合成数据](examples/demo/summary.csv)。

下载项目后，直接用浏览器打开 `examples/demo/dashboard.html`，选择 75% 预算、A 停接新单和 2011-08-29，查看 SKU 20001 的在途库存和采购去向。

## 跑一次小实验

在仓库根目录使用 Python 3.11 或 3.12 创建虚拟环境。

- **macOS / Linux**　依次运行 `python3 -m venv .venv` 和 `source .venv/bin/activate`。
- **Windows PowerShell**　运行 `py -3.12 -m venv .venv`（3.11 则用 `py -3.11`），再将下方的 `python` 换成 `.\.venv\Scripts\python.exe`。

```bash
python -m pip install -r requirements.txt
python check_environment.py
python run.py --skus 3 --scenes S0 S1 --name first
python review.py results/first
```

核对六项审计的 `errors` 均为 0，再打开 `results/first/dashboard.html`。每次重跑请换一个批次名，或省略 `--name` 自动命名。

## 继续研究

- **重算预算与风险情景**　[实验参数](config/base.json) 控制需求、交期与供应能力。[核心代码](src/) 负责预测、整数规划和仿真。[复现步骤](docs/验证记录.md) 包含完整实验、拆单对照、Streamlit 和 UCI 工作簿接入。
- **核对一张采购单**　按[数据字典](docs/数据字典.md)追踪库存和采购流水，用 [SQL](sql/) 核对本地批次的 SQLite 数据库。
- **从第一天开始学习**　按 [21 天实操手册](docs/21天实操手册.md)推进，用[实验记录模板](docs/实验记录模板.md)写下假设、反例和管理建议。

可选数据源为 Chen, D. (2012). [Online Retail II](https://doi.org/10.24432/C5CG6D), UCI Machine Learning Repository，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。程序筛选正向商品交易，处理跨表日期重叠，按训练期选品并逐日汇总。历史销量仅用于近似需求。仓库不含原始交易，供应商、成本和中断事件均为模拟假设。
