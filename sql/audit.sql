-- 结果均为零才通过，逐笔明细覆盖每种预算与场景的第一组随机数。
WITH checks AS (
 SELECT 'stock_flow' AS item, COUNT(*) AS errors FROM inventory
 WHERE opening+received<>filled+closing OR demand<>filled+lost OR MIN(opening,closing,lost,filled)<0
 UNION ALL SELECT 'weekly_limits',COUNT(*) FROM weeks
 WHERE spent>budget+0.00001 OR a>cap_a OR b>cap_b OR c>cap_c OR MIN(a,b,c)<0
 UNION ALL SELECT 'invoice_total',COUNT(*) FROM weeks w
 WHERE ABS(w.spent-COALESCE((SELECT SUM(o.spend) FROM orders o
   WHERE o.budget_ratio=w.budget_ratio AND o.scenario=w.scenario AND o.seed=w.seed
   AND o.policy=w.policy AND o.date=w.date),0))>0.001
 UNION ALL SELECT 'paired_demand',COUNT(*) FROM (SELECT budget_ratio,scenario,seed FROM runs
   GROUP BY budget_ratio,scenario,seed HAVING COUNT(DISTINCT policy)<>3 OR MIN(demand)<>MAX(demand))
 UNION ALL SELECT 'candidate_count',COUNT(*) FROM (SELECT budget_ratio,scenario,seed,date,sku
   FROM candidates GROUP BY budget_ratio,scenario,seed,date,sku HAVING SUM(selected)<>1)
 UNION ALL SELECT 'cost_identity',COUNT(*) FROM runs
 WHERE ABS(total_cost-holding-premium-lost_margin)>0.001
)
SELECT item,errors FROM checks;
