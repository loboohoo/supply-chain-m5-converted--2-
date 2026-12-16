+"""Load the public M5 Walmart data into the schema used by this project.

Required files in data/m5/: sales_train_validation.csv, calendar.csv, sell_prices.csv
The M5 files contain observed sales and prices, but not on-hand inventory,
supplier lead times, purchase costs, or ordering/holding costs. Those operational
inputs are explicitly estimated/configurable assumptions in this project.
"""
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
from src import config as C

REQUIRED = ["sales_train_validation.csv", "calendar.csv", "sell_prices.csv"]


def _check_files():
    missing = [f for f in REQUIRED if not (C.M5_DIR / f).exists()]
    if missing:
        names = "\n".join(f"  - {x}" for x in missing)
        raise FileNotFoundError(
            "M5 source files are missing from " + str(C.M5_DIR) + ".\n" + names +
            "\nDownload the M5 Forecasting - Accuracy dataset from Kaggle and copy these files into data/m5/."
        )


def generate(top_n_items: int = C.TOP_N_ITEMS) -> None:
    """Create normalized daily sales and dimension tables from M5 validation data."""
    _check_files()
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)

    sales_path = C.M5_DIR / "sales_train_validation.csv"
    cal_path = C.M5_DIR / "calendar.csv"
    price_path = C.M5_DIR / "sell_prices.csv"

    # Select highest-volume items across all stores to keep training/backtesting tractable.
    header = pd.read_csv(sales_path, nrows=0).columns.tolist()
    day_dtypes = {c: "int16" for c in header if c.startswith("d_")}
    sales_wide = pd.read_csv(sales_path, dtype=day_dtypes)
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    day_cols = [c for c in sales_wide.columns if c.startswith("d_")]
    if not day_cols:
        raise ValueError("No d_# sales columns found in sales_train_validation.csv")
    item_volume = sales_wide.groupby("item_id")[day_cols].sum().sum(axis=1)
    selected_items = item_volume.nlargest(min(int(top_n_items), item_volume.size)).index
    sales_wide = sales_wide[sales_wide.item_id.isin(selected_items)].copy()

    calendar = pd.read_csv(cal_path)
    needed_cal = ["d", "date", "wm_yr_wk"]
    absent = [c for c in needed_cal if c not in calendar.columns]
    if absent:
        raise ValueError(f"calendar.csv is missing required columns: {absent}")
    calendar = calendar[needed_cal].drop_duplicates("d")
    calendar["date"] = pd.to_datetime(calendar["date"])
    day_map = calendar.set_index("d")["date"]
    available_days = [d for d in day_cols if d in day_map.index]
    if len(available_days) != len(day_cols):
        raise ValueError("Some sales day columns could not be matched to calendar.csv")

    # Wide-to-long conversion: one row per item x store x date.
    sales_long = sales_wide[id_cols + day_cols].melt(
        id_vars=id_cols, value_vars=day_cols, var_name="d", value_name="units_sold")
    sales_long["date"] = sales_long["d"].map(day_map)
    sales_long["units_sold"] = pd.to_numeric(sales_long["units_sold"], errors="coerce").fillna(0).clip(lower=0)
    sales_long["wm_yr_wk"] = sales_long["d"].map(calendar.set_index("d")["wm_yr_wk"])

    prices = pd.read_csv(price_path)
    prices = prices[prices.item_id.isin(selected_items)].copy()
    prices["sell_price"] = pd.to_numeric(prices["sell_price"], errors="coerce")
    sales_long = sales_long.merge(
        prices[["store_id", "item_id", "wm_yr_wk", "sell_price"]],
        on=["store_id", "item_id", "wm_yr_wk"], how="left", validate="many_to_one")

    # M5 has no daily promotion flag. Preserve price changes as price_rel and use promo_flag=0.
    item_price = prices.groupby("item_id")["sell_price"].median().rename("unit_price")
    sales_long = sales_long.merge(item_price, on="item_id", how="left")
    sales_long["price"] = sales_long["sell_price"].fillna(sales_long["unit_price"])
    sales_long["price"] = sales_long["price"].fillna(sales_long["unit_price"].median())
    sales_long["promo_flag"] = 0

    # Drop incomplete boundary weeks so all weekly observations have seven days.
    sales_long["week_start"] = sales_long["date"].dt.to_period("W-SUN").dt.start_time
    week_sizes = sales_long.groupby("week_start")["date"].nunique()
    full_weeks = week_sizes[week_sizes == 7].index
    sales_long = sales_long[sales_long.week_start.isin(full_weeks)].copy()

    # Dimension tables. Costs and supplier operations are estimates, not M5 facts.
    item_dim = sales_wide[["item_id", "dept_id", "cat_id"]].drop_duplicates("item_id")
    products = item_dim.merge(item_price.reset_index(), on="item_id", how="left")
    products = products.rename(columns={"item_id": "product_id", "cat_id": "category", "dept_id": "department"})
    products["product_name"] = products["product_id"]
    products["supplier_id"] = [f"SUP_{i % 10 + 1:02d}" for i in range(len(products))]
    products["unit_cost"] = products["unit_price"] * C.UNIT_COST_FACTOR
    products["holding_cost_rate"] = C.DEFAULT_HOLDING_COST_RATE
    products["ordering_cost"] = C.DEFAULT_ORDERING_COST
    products["unit_price"] = products["unit_price"].fillna(products["unit_price"].median())
    products["unit_cost"] = products["unit_cost"].fillna(products["unit_price"] * C.UNIT_COST_FACTOR)

    suppliers = pd.DataFrame([
        {"supplier_id": f"SUP_{i:02d}", "supplier_name": f"Assumed supplier {i:02d}",
         "lead_time_mean": C.DEFAULT_LEAD_TIME_MEAN,
         "lead_time_std": C.DEFAULT_LEAD_TIME_STD}
        for i in range(1, 11)
    ])
    store_dim = sales_wide[["store_id", "state_id"]].drop_duplicates("store_id")
    regions = store_dim.rename(columns={"store_id": "region_id", "state_id": "region_name"})

    daily = sales_long[["date", "item_id", "store_id", "units_sold", "price", "promo_flag"]].copy()
    daily = daily.rename(columns={"item_id": "product_id", "store_id": "region_id"})
    daily["date"] = daily["date"].dt.strftime("%Y-%m-%d")
    daily = daily.groupby(["date", "product_id", "region_id"], as_index=False).agg(
        units_sold=("units_sold", "sum"), price=("price", "mean"), promo_flag=("promo_flag", "max"))

    with sqlite3.connect(C.DB_PATH) as con:
        for name, df in [("suppliers", suppliers), ("regions", regions),
                         ("products", products), ("sales_daily", daily)]:
            df.to_sql(name, con, if_exists="replace", index=False)
        con.execute("CREATE INDEX IF NOT EXISTS ix_sales ON sales_daily(product_id, region_id, date)")

    print(f"Loaded M5 data: {len(products):,} items x {len(regions):,} stores; "
          f"{len(daily):,} item-store-day rows from {daily.date.min()} to {daily.date.max()}.")
    print("Note: lead times, unit costs, holding costs and ordering costs are assumed inputs, not M5 observations.")


if __name__ == "__main__":
    generate()
