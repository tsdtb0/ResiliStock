# ResiliStock

Inventory and procurement optimization under supply disruptions and budget constraints, using Python, SQL, and operations research.

**低价供应商暂停接单两周，预算又只能覆盖正常需求的 75%，该给哪些商品补货？** ResiliStock 用英国零售商的历史交易近似需求，对比固定目标、动态补货和多供应商联合选单。另用 Kaufland 的独立日销量与补货规则检验订货倍数和重点保供的影响。

[研究报告](docs/研究报告.md) · [真实数据回测](docs/真实数据回测.md) · [复现指南](docs/验证记录.md) · [文件索引](docs/文件索引.md)

## 主要结果

**按销量划分的 A 类能代表业务重点吗？** Kaufland 的 69 种商品中，零售商指定的 3 种重点商品只有 2 种属于销量 A 类。在整批订货、75% 预算和复合冲击下，P3 将优先对象从 A 类改为指定商品，重点满足率从 **56.89% 提高到 86.18%**，其余商品从 **58.94% 降至 36.72%**。30 轮中只有 5 轮的重点满足率达到 90%。[独立验证与适用边界](docs/研究报告.md#独立零售数据验证) · [2,310 条回放](examples/kaufland/runs.csv) · [复跑方法](docs/验证记录.md#kaufland-独立数据复验)

**只掌握销量与库存时，该选哪种补货策略？** 在早期冻结的 30 种商品上，2011 年秋季复合冲击、75% 预算下，修正缺货反馈后，P2 的平均相关成本为 £8,519.93，A 类满足率 90.32%。修正后的 P3 多满足 3.80 个百分点的整体需求，成本多 £824.89，A 类满足率低 21.13 个百分点。P3 有 23/30 轮短暂达标，连续两周达标的为 0/30。[七组复验与决策示例](docs/研究报告.md#用库存状态修正销量后如何选单) · [3,960 条逐轮记录](examples/resilience/runs.csv) · [复现与历史差异](docs/验证记录.md#库存修正与持续恢复)

### 主实验的固定目标对照

在 2011 年 8 至 11 月上述情景的 30 组配对模拟中，协同优化相对固定目标的平均相关成本降低 **16.64%**，整体满足率从 **53.81%** 提升到 **74.84%**。同期 A 类商品满足率下降 3.67 个百分点，平均库存金额增加 £701.60。若周预算进一步降至 50%，五种情景下的成本优势均消失。

用前一年独立选出的 30 种商品复验，停接新单时的成本降幅缩至 **3.13%**。复合冲击下，平均成本反而高 £64.45，配对区间包含零。两组商品没有重合，不能将变化单独归因于年份。[两期对照和统计边界](docs/研究报告.md#换一批商品结论还成立吗) · [复现命令](docs/验证记录.md#早期窗口与主回测配对)

[固定商品组复验](docs/研究报告.md#固定同一组商品后结论如何变化)发现，换成两期训练均达标的 30 种商品后，早期复合冲击下 P3 比 P1 平均节省 £667.81。该名单使用后期训练数据筛选留存商品，适用于回顾性分析。后期动态补货 P2 的平均成本和供货表现优于 P3。[复现命令](docs/验证记录.md#固定商品组复验)

[沿用早期全部 30 种商品](docs/研究报告.md#沿用早期全部商品会怎样)时，后期停接新单情景下，P3 相对 P2 的整体满足率提高 **4.50 个百分点**，但相关成本增加 £577.09，A 类满足率下降 19.20 个百分点。[A 类服务保护实验](docs/研究报告.md#给-a-类商品额外权重有用吗)中，每件 £2 的额外权重将这一差距缩至 10.51 个百分点，早期同一方案却使整体满足率下降 1.99 个百分点。[复现命令](docs/验证记录.md#冻结早期名单复验)

如果采购端只能看到已售件数，而不能看到缺货造成的未成交需求，后期冻结名单的 P2 与 P3 在两种冲击下整体满足率均下降；S4 中 P3 相关成本增加 £455.41、整体满足率下降 3.20 个百分点。采购支出下降不代表总成本下降。[需求观测对照](docs/研究报告.md#只看已售件数会怎样) · [复现命令](docs/验证记录.md#需求观测敏感性)

![三档采购预算与五种风险情景的对照](docs/figures/budgets.svg)

- 主实验覆盖 30 种商品、单仓、3 个模拟供应商、5 种情景、3 档预算、3 种策略，每组 30 个相同种子，共 [1,350 条回放](examples/uci/runs.csv)。
- [210 条配对对照](examples/uci/sensitivity.csv)检验应急渠道、预测选型、缺货损失、服务软目标和拆单。相关成本只计持有费、丢失毛利与采购溢价，采购支出另受预算约束。
- 销量来自公开交易。供应商、采购价、初始库存及中断情景均为假设，结果不能视作真实企业经营业绩。

## 查看结果

下载仓库后用浏览器打开 [examples/uci/dashboard.html](examples/uci/dashboard.html)，无需安装 Python。可切换预算和情景，追踪滚动满足率，并按周查看 P3 采购分配。GitHub 文件页只展示源代码。

需要筛选商品、比较供应商或发起新实验时，在项目根目录使用 Python 3.11 或 3.12 运行下列命令。交互页默认载入已发布的 UCI 结果。

```bash
python -m pip install -r requirements-extra.txt
python -m streamlit run dashboard/app.py
```

新实验默认选择 3 种商品，也可选 10 或 30 种。周采购单列出三家供应商的用量和可用余额，支持导出带情景、预算、种子和来源的订单。切换为本地 UCI 输入前需准备工作簿，查看已发布样例无需下载原表。

在「策略比较」展开「缺货修正与持续恢复」，选择商品组和冲击，调整整体、A 类满足率下限，查看同时达标的最低平均成本方案。历史筛选与上方主实验独立。新实验可选「销量与库存修正」和「A 类优先选单」，默认设置保持不变。

在同一页展开「Kaufland 独立验证」，可切换按件与整批下单、预算、仓储费和到货信息。该组成本用模拟点数表示，不能与 UCI 的英镑金额相加或换算。

## 复现实验

在已激活的虚拟环境中执行。只用基础依赖即可运行默认的 SciPy / HiGHS 求解器。

```bash
python -m pip install -r requirements.txt
python check_environment.py
python review.py --archive
python -m unittest discover -s tests -v
python run.py --skus 3 --scenes S0 S1 --name smoke
python review.py results/smoke
```

**核对公开归档**　`python review.py --archive` 直接检查仓库中的十一个样例，无需下载原表或重跑研究。指定 `python review.py --archive examples/kaufland` 可单独核对独立验证。跨期和敏感性研究会读取同级目录的基准记录，请保留完整的 `examples/` 目录。程序对照元数据检查回放组合、成本与需求，复算对应的汇总和配对统计，并核对已有的审计错误数。ETA 对照仅有回放与配对记录。归档检查不能重建缺失的数据库流水，也不能证明原始交易或模拟假设正确。

**核对本地完整批次**　`python review.py results/smoke` 只读打开已完成批次的 `resilistock.db`，检查 SQLite 完整性，执行六项 SQL 审计，并对照 `run.json` 检查回放和汇总。库存与订单等明细核账覆盖首个种子。若仍有未合入的事务文件，请先正常关闭写入程序。两种入口均以退出码 0 表示通过，缺文件、审计异常或数据不符时返回非零退出码。

完整回测使用 UCI 官方数据。每次运行新建一个批次，已存在的名称不能覆盖。使用 `--config` 时先检查字段类型、数值与日历；实验失败时清理本次未完成的批次。正式实验会进行多轮整数规划，耗时高于上面的合成样例。

```bash
python -m src.download
python run.py --source uci --budgets 0.50 0.75 1.00 --reps 30 --name uci30
python review.py results/uci30
python -m src.sensitivity results/uci30
python -m src.figures results/uci30
```

## 到货日信息有多重要？

在 A 暂停接单且预算为 75% 的情景中，P3 从下单后确认到货日切换为只掌握承诺日和收货状态，平均相关成本增加 £68.22，整体满足率从 74.84% 变为 74.59%。30 个种子共享同一条历史销量路径。整体满足率差的配对区间包含零。详见[到货信息对照](examples/eta_sensitivity/report.md)。

以下命令从同一工作簿另建批次，比较两种模式。只运行单一模式时可以在 `run.py` 后添加 `--eta-visibility promised`，默认模式为 `confirmed`。

```bash
python -m src.eta_sensitivity --reps 30 --output results/eta_sensitivity
```

## 模型与目录

![从清洗到策略回放的数据流](docs/架构图.svg)

- [src/](src/) 按训练期销售额和波动分层，比较 MA28、SES、Croston 和 SBA。每周在 28 天需求样本上评估采购候选，用 0-1 整数规划分配预算与供应能力，随后按日回放。详见[模型和假设](docs/业务与模型说明.md)及[参数依据](docs/参数依据.md)。
- [config/](config/) 保存实验参数。[sql/](sql/) 提供索引、六项对账与业务查询。[数据字典](docs/数据字典.md)解释各表的粒度和字段。
- [examples/](examples/) 保存 UCI、Kaufland 研究结果和原有的两批合成对照。[dashboard/](dashboard/) 提供离线模板与交互入口。[tests/](tests/) 覆盖数据、预测、选单、回放、导出与浏览器检查。

## 数据归属

Kaufland 与 Data Science Society 的 [Datathon 2020 零售补货案例](https://www.datasciencesociety.net/kaufland-case-2020/)提供独立日销量、商品主数据与业务规则。仓库发布汇总和模拟回放。采购价、供应商、预算和交付过程仍属实验设定，不能据此宣称企业实际节约。

Chen, D. (2012). [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii). UCI Machine Learning Repository. [DOI 10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本项目筛选正向交易、去除跨表重叠日期、抽样商品并按日汇总。仓库仅发布衍生结果，原始工作簿和客户标识不随仓库分发。
