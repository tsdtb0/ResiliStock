-- 1. 销售额贡献和需求波动的关系
SELECT abc, xyz, COUNT(*) AS sku_count, ROUND(SUM(train_revenue),2) AS revenue_gbp,
       ROUND(AVG(weekly_cv),3) AS mean_cv
FROM products GROUP BY abc,xyz ORDER BY abc,xyz;

-- 2. 复合风险下，应优先查看哪些预算与供货的权衡
SELECT ROUND(budget_ratio*100,1) AS budget_pct, policy,
       ROUND(total_cost,2) AS relevant_gbp, ROUND(fill*100,2) AS fill_pct,
       ROUND(fill_a*100,2) AS a_pct, ROUND(delta_fill_pp,2) AS difference_pp,
       ROUND(delta_cost,2) AS difference_gbp, recovered, censored
FROM summary WHERE scenario='S4' ORDER BY budget_ratio,policy;

-- 3. 聚焦标称预算 75% 下的断供情景，列出首轮缺货最多的 10 种商品
SELECT i.sku, p.abc, p.xyz, SUM(i.lost) AS lost_units,
       ROUND(100.0*SUM(i.filled)/NULLIF(SUM(i.demand),0),2) AS fill_pct
FROM inventory i JOIN products p ON p.sku=i.sku
WHERE i.policy='P3' AND i.scenario='S1' AND i.budget_ratio=.75
GROUP BY i.sku,p.abc,p.xyz ORDER BY lost_units DESC, i.sku LIMIT 10;

-- 4. 首轮事件第一周，哪种采购方案的预期损失下降最多
SELECT date,sku,a,b,c,ROUND(spend,2) AS spent_gbp,
       ROUND(vs_skip,2) AS expected_avoided_gbp
FROM candidates WHERE scenario='S1' AND budget_ratio=.75 AND selected=1
AND date=(SELECT MIN(date) FROM inventory WHERE scenario='S1' AND event=1)
ORDER BY vs_skip DESC LIMIT 10;

-- 5. 各周剩余额度，观察有余额但仍缺货的周
WITH by_week AS (
 SELECT w.date, w.free, SUM(i.lost) AS lost_units
 FROM weeks w JOIN inventory i
   ON w.policy=i.policy AND w.scenario=i.scenario AND w.budget_ratio=i.budget_ratio AND w.seed=i.seed
  AND i.date>=w.date AND i.date<date(w.date,'+7 days')
 WHERE w.policy='P3' AND w.scenario='S1' AND w.budget_ratio=.75
 GROUP BY w.date,w.free
)
SELECT * FROM by_week WHERE free>0 AND lost_units>0 ORDER BY date;
