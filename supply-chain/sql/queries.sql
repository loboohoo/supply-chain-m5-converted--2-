-- Example analytics queries (SQLite). Run after `python run_pipeline.py`.
-- sqlite3 data/supply_chain.db < sql/queries.sql

-- 1) ABC classification by trailing-year revenue
WITH rev AS (
  SELECT product_id, SUM(units_sold * price) AS revenue
  FROM sales_daily
  WHERE date >= date((SELECT MAX(date) FROM sales_daily), '-364 day')
  GROUP BY product_id
), ranked AS (
  SELECT product_id, revenue,
         SUM(revenue) OVER (ORDER BY revenue DESC) * 1.0 / SUM(revenue) OVER () AS cum_share
  FROM rev
)
SELECT product_id, ROUND(revenue, 0) AS revenue, ROUND(cum_share, 3) AS cum_share,
       CASE WHEN cum_share <= 0.80 THEN 'A' WHEN cum_share <= 0.95 THEN 'B' ELSE 'C' END AS abc_class
FROM ranked ORDER BY revenue DESC LIMIT 10;

-- 2) Stockout / overstock risk by region
SELECT r.region_name,
       SUM(p.risk_flag = 'Stockout risk') AS stockout_risk_items,
       SUM(p.risk_flag = 'Overstock')     AS overstock_items,
       COUNT(*)                           AS total_items
FROM inventory_plan p JOIN regions r USING(region_id)
GROUP BY r.region_name ORDER BY stockout_risk_items DESC;

-- 3) A-class products with stockout risk (highest priority)
SELECT product_id, region_id, ROUND(on_hand_end) AS on_hand, ROUND(days_cover_on_hand, 1) AS days_cover,
       ROUND(reorder_point) AS reorder_point, ROUND(on_order_end) AS on_order
FROM inventory_plan
WHERE abc_class = 'A' AND risk_flag = 'Stockout risk'
ORDER BY days_cover_on_hand LIMIT 15;

-- 4) Policy comparison by category
SELECT category, policy,
       ROUND(AVG(fill_rate_pct), 1) AS avg_fill_rate_pct,
       SUM(stockout_days)           AS stockout_days,
       ROUND(SUM(total_cost), 0)    AS total_cost
FROM policy_backtest GROUP BY category, policy ORDER BY category, policy;

-- 5) Forecast accuracy by week (test window)
SELECT week_start, ROUND(SUM(forecast)) AS forecast, SUM(actual) AS actual,
       ROUND(100.0 * SUM(ABS(forecast - actual)) / SUM(actual), 1) AS wape_pct
FROM forecasts WHERE split = 'test' GROUP BY week_start ORDER BY week_start;
