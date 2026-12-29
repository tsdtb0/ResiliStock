# ResiliStock ｜ 资金受限时，哪些商品值得优先补货？

Inventory and procurement optimization under supply disruptions and budget constraints, using Python, SQL, and operations research.

一家单仓零售商按周采购、按日履约。便宜的供应商接单慢，快的供应商会收取溢价。项目使用稳定的实验口径，比较固定库存目标、分类动态补货和联合优化在不同预算与中断条件下的表现。**所有供应能力、成本和事件均为假设**。随包数据完全合成。

[安装与首次运行](#安装与首次运行) · [模拟实验报告](examples/demo/report.md) · [业务与模型](docs/业务与模型说明.md) · [验证记录](docs/验证记录.md) · [贡献指南](CONTRIBUTING.md)

## 快速开始

**V1.0 · Python 3.11 / 3.12**　先看一个采购难题。预算降至 75% 且供应商 A 停接新单时，协同优化比固定目标策略平均少支出 £3,819.67 的相关成本，整体满足率下降 0.98 个百分点。该结果来自 30 组配对模拟，能否接受取决于服务承诺。

在项目根目录激活虚拟环境后运行以下命令。首次配置见下方分平台说明。

```bash
python -m pip install -r requirements.txt
python check_environment.py
python run.py --skus 3 --scenes S0 S1 --name first
python review.py results/first
```

打开 `results/first/dashboard.html` 查看结果。重新实验时请使用新批次名。

| 目录 | 内容 |
| --- | --- |
| [src](src/) · [config](config/) | 数据清洗、预测、优化、仿真及实验参数 |
| [tests](tests/) · [sql](sql/) | 自动测试、库存与预算审计 |
| [dashboard](dashboard/) · [examples](examples/) | Streamlit 实验台与两批冻结的合成样例 |
| [docs](docs/) | 数据字典、研究假设、复盘与学习手册 |
| `data/` · `results/` | 本地数据与运行结果，默认忽略 |

## 先看一次完整的决策

1. 打开 `examples/demo/dashboard.html`。若手机的文件预览不运行脚本，可改看 `examples/demo/report.md`。
2. 选择 75% 预算和“A 停接新单”。查看相关成本、全体满足率、A 类商品满足率。商品 A 类和供应商 A 是两个不同的概念。
3. 采购周选 2011-08-29，检查 A 的采购量是否为零。切换到 2011-09-12，查看复供后的采购变化。停接前已下的订单仍可到货。
4. 查看 `docs/21天实操手册.md`。先跑 3 个 SKU，再逐步推进。所有操作均可在本机完成。

**探索性对照**　先读 [一笔真实运行的模拟采购记录](docs/案例复盘.md)。随包的 examples/split 使用 75% 预算和 S1，新增 B+C 拆单候选。安装后执行 `python compare.py examples/demo examples/split`，可直接从两批实验复算差值。要重新生成，请使用 `python run.py --source demo --scenes S1 --budgets 0.75 --reps 30 --split-bc --name split_s1`。本次模拟中的结果和案例均不可直接写成企业业绩。

## 安装与首次运行

建议使用 Python 3.11 或 3.12。把整个压缩包解压，在含有 `run.py` 的目录中打开终端。没有仓库也能运行。默认求解器是 SciPy / HiGHS，选装 PuLP / CBC 后可以切换。安装依赖需要网络，已安装后演示计算不需要联网。

**Windows PowerShell** 可直接指定虚拟环境解释器，无须改系统执行策略。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe check_environment.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe run.py --skus 3 --scenes S0 S1 --name first
.\.venv\Scripts\python.exe review.py results/first
```

如果本机只有 3.11，首行改用 `py -3.11`。已使用 VS Code 选中 .venv 解释器并激活时，下文中的 python 可直接使用。否则把 python 替换为 `.\.venv\Scripts\python.exe`。

**macOS 或 Linux** 可执行以下命令。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_environment.py
python -m unittest discover -s tests -v
python run.py --skus 3 --scenes S0 S1 --name first
python review.py results/first
```

检查 `results/first/audit.csv` 中的 errors 均为零。每次运行使用独立目录，重跑时更换 `--name` 或省略，程序会自动加时间戳。只跑了部分情景时，针对 S4 等未运行情景的查询会返回空表。

## 完整实验

```bash
python run.py --source demo --budgets 0.50 0.75 1.00 --reps 30 --workers 2 --name demo30
python review.py results/demo30
```

这将运行 450 组配对比较，共 1,350 次策略回放。计算需要时间，先用 `--reps 1` 核实环境。内存较少时使用 `--workers 1`。运行参数见 `python run.py --help`。主输出均在 `results/批次名/`。

| 文件 | 用途 |
|---|---|
| dashboard.html、report.md | 离线复盘与可编辑的结果摘要 |
| audit.csv、cleaning.csv、run.json | 口径核对、清洗行数、参数及版本 |
| products.csv、sales.csv、forecasts.csv、suppliers.csv | 商品、日销量、验证误差、模拟货源 |
| runs.csv、summary.csv | 所有种子的策略结果及配对汇总 |
| weeks.csv、inventory.csv、orders.csv、candidates.csv | 第一轮的周预算、日库存、实下采购单与 P3 方案比较 |
| resilistock.db | 同批 SQLite 数据库，可运行 sql/ 下的查询 |

包内 `examples/demo/` 为一个冻结的演示批次，公开版保留复盘页面、报告、配置及对照和交互所需的合成数据。两批示例均省略数据库、sales.csv、inventory.csv 和 candidates.csv。需要这些文件或执行 SQL 时，请先用上面的命令生成完整的 results/demo30，拆单对照则生成 results/split_s1。演示数据与真实数据的产物分开存放。重新生成报告可执行 `python -m src.publish results/demo30`，该命令会更新这个批次的两个报告文件。

## 接入 UCI 交易

从 [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) 下载并解压 `online_retail_II.xlsx`，放到 `data/raw/`。也可用 `--input "工作簿的完整路径"` 指向其他位置。不要重存原表，不要上传原始交易数据。第一次核实样本数、跨年度重叠日期、非商品编码和活跃日，再确定正式参数。

```bash
python run.py --source uci --reps 1 --scenes S0 S1 --name uci_check
python run.py --source uci --budgets 0.50 0.75 1.00 --reps 30 --workers 2 --name uci_final
python review.py results/uci_final
```

运行前在 `docs/实验记录模板.md` 记录正式比较方案。若以测试期结果调参，后续结果应标注为探索性分析。没有真实采购订单、库存水平、缺货记录或损失金额，销售数量只作为需求代理。未做真实企业部署或降本承诺。

数据出处为 Chen, D. (2012). [Online Retail II](https://doi.org/10.24432/C5CG6D), UCI Machine Learning Repository，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。变换包括按规则排除非商品交易、日期去重、训练期选品及日汇总。合成样本没有使用 UCI 交易行。

## 可选技术路线

```bash
python -m pip install -r requirements-extra.txt
python check_environment.py --extra
python run.py --skus 3 --solver pulp --scenes S1 --name cbc_check
python -m streamlit run dashboard/app.py
```

前两条可检查附加库和 CBC。Streamlit 可以设置新预算、风险类型并重新运行，预生成 HTML 只能切换已有实验。选装组件安装不便时，默认脚本已经覆盖完整的决策流程。

## 接手项目

- 从 `docs/业务与模型说明.md` 理解业务假设、限定条件和 0-1 规划公式。
- 从 `docs/数据字典.md` 追踪一个数值如何从交易流向计划和实际结果。
- 用 `docs/21天实操手册.md` 安排实践，最后用 `docs/交接与答辩.md` 核对仓库迁移和简历表述。
- 源代码按数据、预测、规划、仿真、实验、发布拆在 `src/`。项目包没有绑定 Git 远端，不含登录令牌。
