# 如何提交改动

从最新 main 建立独立分支，每次 PR 聚焦一个业务问题。保留 examples 中的基线，将新结果写到独立的 results 批次。

## 本地验证

按 README 设置虚拟环境，然后运行以下命令。

```bash
python check_environment.py
python -m unittest discover -s tests -v
python run.py --skus 3 --scenes S0 S1 --name pr_check
python review.py results/pr_check
```

确认六项审计错误数均为零。涉及策略时，固定需求、情景、预算和随机种子，比较相关成本与满足率。涉及 UI 时，切换情景和采购周并核对一张采购单。

## 数据与归属

仅提交可公开的合成样例。保留 README 中的 UCI 归属和变换说明。提交前检查暂存差异，排除原始交易、客户标识、本机路径、密钥和私人笔记。
