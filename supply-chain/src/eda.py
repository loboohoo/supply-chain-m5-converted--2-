"""Exploratory data analysis exports for the M5 retail dataset."""
import sqlite3
import pandas as pd
from src import config as C


def run_eda(con: sqlite3.Connection) -> dict[str, pd.DataFrame]:
    sales = pd.read_sql("SELECT date, product_id, region_id, units_sold, price FROM sales_daily", con,
                        parse_dates=["date"])
    sales["month"] = sales["date"].dt.to_period("M").astype(str)
    outputs = {
        "eda_category_summary": pd.read_sql(
            "SELECT p.category, SUM(s.units_sold) AS units_sold, "
            "SUM(s.units_sold*s.price) AS estimated_revenue, "
            "COUNT(DISTINCT s.product_id) AS products, COUNT(DISTINCT s.region_id) AS stores "
            "FROM sales_daily s JOIN products p USING(product_id) GROUP BY p.category", con),
        "eda_store_summary": pd.read_sql(
            "SELECT region_id AS store_id, SUM(units_sold) AS units_sold, "
            "SUM(units_sold*price) AS estimated_revenue "
            "FROM sales_daily GROUP BY region_id ORDER BY units_sold DESC", con),
        "eda_product_summary": pd.read_sql(
            "SELECT product_id, SUM(units_sold) AS units_sold, AVG(price) AS avg_price, "
            "COUNT(*) AS observed_days, AVG(CASE WHEN units_sold=0 THEN 1.0 ELSE 0.0 END) AS zero_sales_day_share "
            "FROM sales_daily GROUP BY product_id ORDER BY units_sold DESC", con),
        "eda_monthly_trend": sales.groupby("month", as_index=False)["units_sold"].sum(),
    }
    # Compute monthly revenue separately to avoid mixing aggregation semantics.
    monthly_rev = sales.assign(revenue=sales.units_sold * sales.price).groupby("month", as_index=False)["revenue"].sum()
    outputs["eda_monthly_trend"] = outputs["eda_monthly_trend"].merge(monthly_rev, on="month", how="left")
    C.PBI_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in outputs.items():
        df.to_csv(C.PBI_DIR / f"{name}.csv", index=False)
    return outputs
