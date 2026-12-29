CREATE UNIQUE INDEX sales_key ON sales(date,sku);
CREATE UNIQUE INDEX sku_key ON products(sku);
CREATE UNIQUE INDEX runs_key ON runs(budget_ratio,scenario,policy,seed);
CREATE UNIQUE INDEX inventory_key ON inventory(budget_ratio,scenario,policy,seed,sku,date);
CREATE UNIQUE INDEX plan_key ON weeks(budget_ratio,scenario,policy,seed,date);
CREATE INDEX orders_key ON orders(budget_ratio,scenario,policy,seed,date);
