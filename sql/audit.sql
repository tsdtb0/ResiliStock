-- 结果均为零才通过，逐笔明细覆盖每种预算与场景的第一组随机数。
WITH
trace_runs AS (
 SELECT * FROM runs WHERE seed=(SELECT MIN(seed) FROM runs)
),
bounds AS (
 SELECT MIN(date) AS first_day FROM (
   SELECT MIN(date) AS date FROM inventory UNION ALL SELECT MIN(date) FROM weeks
 )
),
test_days AS (
 SELECT DISTINCT s.date FROM sales s, bounds b WHERE s.date>=b.first_day
),
plan_days AS (
 SELECT t.date FROM test_days t, bounds b
 WHERE CAST(julianday(t.date)-julianday(b.first_day) AS INTEGER)%7=0
),
expected_stock AS (
 SELECT r.budget_ratio,r.scenario,r.policy,r.seed,p.sku,d.date
 FROM trace_runs r CROSS JOIN products p CROSS JOIN test_days d
),
expected_weeks AS (
 SELECT r.budget_ratio,r.scenario,r.policy,r.seed,d.date
 FROM trace_runs r CROSS JOIN plan_days d
),
stock_totals AS (
 SELECT budget_ratio,scenario,policy,seed,SUM(demand) AS demand,SUM(filled) AS filled,
        SUM(CASE WHEN date=(SELECT MAX(date) FROM test_days) THEN closing ELSE 0 END) AS closing
 FROM inventory GROUP BY budget_ratio,scenario,policy,seed
),
week_orders AS (
 SELECT budget_ratio,scenario,policy,seed,date,SUM(spend) AS spend,
   SUM(CASE WHEN supplier='A' THEN units ELSE 0 END) AS a,
   SUM(CASE WHEN supplier='B' THEN units ELSE 0 END) AS b,
   SUM(CASE WHEN supplier='C' THEN units ELSE 0 END) AS c
 FROM orders GROUP BY budget_ratio,scenario,policy,seed,date
),
sku_orders AS (
 SELECT budget_ratio,scenario,policy,seed,date,sku,SUM(spend) AS spend,
   SUM(CASE WHEN supplier='A' THEN units ELSE 0 END) AS a,
   SUM(CASE WHEN supplier='B' THEN units ELSE 0 END) AS b,
   SUM(CASE WHEN supplier='C' THEN units ELSE 0 END) AS c
 FROM orders WHERE policy='P3' GROUP BY budget_ratio,scenario,policy,seed,date,sku
),
candidate_picks AS (
 SELECT budget_ratio,scenario,policy,seed,date,sku,SUM(selected) AS picks,
   SUM(selected*a) AS a,SUM(selected*b) AS b,SUM(selected*c) AS c,
   SUM(selected*spend) AS spend
 FROM candidates GROUP BY budget_ratio,scenario,policy,seed,date,sku
),
checks AS (
 SELECT 'stock_flow' AS item,
   (SELECT COUNT(*) FROM inventory
    WHERE opening+received<>filled+closing OR demand<>filled+lost OR MIN(opening,received,closing,lost,filled,demand)<0)
   + (SELECT COUNT(*) FROM expected_stock e LEFT JOIN inventory i
      USING(budget_ratio,scenario,policy,seed,date,sku) WHERE i.sku IS NULL)
   + (SELECT COUNT(*) FROM inventory i LEFT JOIN expected_stock e
      USING(budget_ratio,scenario,policy,seed,date,sku) WHERE e.sku IS NULL)
   + (SELECT COUNT(*) FROM trace_runs r LEFT JOIN stock_totals t
      USING(budget_ratio,scenario,policy,seed) WHERE t.seed IS NULL OR
      r.demand<>t.demand OR r.filled<>t.filled OR r.end_stock<>t.closing) AS errors
 UNION ALL SELECT 'weekly_limits',
   (SELECT COUNT(*) FROM weeks
    WHERE spent>budget+0.00001 OR ABS(free+spent-budget)>0.001 OR a>cap_a OR b>cap_b OR c>cap_c OR MIN(a,b,c,spent,budget)<0)
   + (SELECT COUNT(*) FROM expected_weeks e LEFT JOIN weeks w
      USING(budget_ratio,scenario,policy,seed,date) WHERE w.date IS NULL)
   + (SELECT COUNT(*) FROM weeks w LEFT JOIN expected_weeks e
      USING(budget_ratio,scenario,policy,seed,date) WHERE e.date IS NULL)
 UNION ALL SELECT 'invoice_total',
   (SELECT COUNT(*) FROM weeks w LEFT JOIN week_orders o
     USING(budget_ratio,scenario,policy,seed,date)
     WHERE ABS(w.spent-COALESCE(o.spend,0))>0.001 OR w.a<>COALESCE(o.a,0)
        OR w.b<>COALESCE(o.b,0) OR w.c<>COALESCE(o.c,0))
   + (SELECT COUNT(*) FROM week_orders o LEFT JOIN weeks w
      USING(budget_ratio,scenario,policy,seed,date) WHERE w.date IS NULL)
   + (SELECT COUNT(*) FROM orders
      WHERE supplier NOT IN ('A','B','C') OR MIN(units,spend,unit_price)<=0
         OR ABS(spend-units*unit_price)>0.001)
 UNION ALL SELECT 'paired_demand',COUNT(*) FROM (SELECT budget_ratio,scenario,seed FROM runs
   GROUP BY budget_ratio,scenario,seed HAVING COUNT(DISTINCT policy)<>3 OR MIN(demand)<>MAX(demand))
 UNION ALL SELECT 'candidate_count',
   (SELECT COUNT(*) FROM expected_weeks e CROSS JOIN products p
      LEFT JOIN candidate_picks c
      ON c.budget_ratio=e.budget_ratio AND c.scenario=e.scenario AND c.policy=e.policy
      AND c.seed=e.seed AND c.date=e.date AND c.sku=p.sku
      WHERE e.policy='P3' AND (c.picks IS NULL OR c.picks<>1))
   + (SELECT COUNT(*) FROM candidates WHERE selected NOT IN (0,1) OR policy<>'P3')
   + (SELECT COUNT(*) FROM candidate_picks c
      LEFT JOIN expected_weeks e USING(budget_ratio,scenario,policy,seed,date)
      LEFT JOIN products p USING(sku)
      WHERE e.date IS NULL OR p.sku IS NULL)
   + (SELECT COUNT(*) FROM candidate_picks c LEFT JOIN sku_orders o
      USING(budget_ratio,scenario,policy,seed,date,sku)
      WHERE c.a<>COALESCE(o.a,0) OR c.b<>COALESCE(o.b,0)
         OR c.c<>COALESCE(o.c,0) OR ABS(c.spend-COALESCE(o.spend,0))>0.001)
   + (SELECT COUNT(*) FROM sku_orders o LEFT JOIN candidate_picks c
      USING(budget_ratio,scenario,policy,seed,date,sku) WHERE c.sku IS NULL)
 UNION ALL SELECT 'cost_identity',COUNT(*) FROM runs
 WHERE ABS(total_cost-holding-premium-lost_margin)>0.001
)
SELECT item,errors FROM checks;
