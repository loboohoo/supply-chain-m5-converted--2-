"""End-to-end pipeline: data -> forecast -> inventory optimisation -> back-test -> exports."""
import sqlite3
import numpy as np
import pandas as pd
from src import config as C
from src.m5_data import generate
from src.eda import run_eda
from src.forecast import run_forecasts, metrics
from src.inventory import backtest, summarise_backtest, build_plan


def main(regenerate: bool = True):
    if regenerate or not C.DB_PATH.exists():
        generate()
    C.PBI_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(C.DB_PATH)

    # 0) Exploratory data analysis ------------------------------------------
    eda_outputs = run_eda(con)
    print("\n=== EDA exports ===")
    print("\n".join(f"{name}: {len(df):,} rows" for name, df in eda_outputs.items()))

    # 1) Forecasting ---------------------------------------------------------
    w, cal, test, future, (c0, t0, n) = run_forecasts(con)
    print("\n=== Forecast accuracy (last %d weeks, out-of-sample) ===" % C.TEST_WEEKS)
    overall = metrics(test)
    print(overall.round(2).to_string(index=False))
    by_cat = pd.concat({cat: metrics(group).set_index("model")["WAPE_%"]
                        for cat, group in test.groupby("category")}, axis=1).T.round(1)
    print("\nWAPE % by category:\n", by_cat.to_string())

    # 2) Back-test of inventory policies ------------------------------------
    res, base = backtest(con, w, cal, test, t0, n)
    summary = summarise_backtest(res)
    print("\n=== Policy back-test (%d weeks, %d product-region series) ===" % (C.TEST_WEEKS, res.series_id.nunique()))
    print(summary.to_string())

    # 3) Current reorder plan with risk flags -------------------------------
    end_state = (res[res.policy == "optimized"].set_index("series_id")[["on_hand_end", "on_order_end"]])
    plan = build_plan(con, w, test, future, base, end_state)

    rev = pd.read_sql("SELECT product_id, SUM(units_sold*price) AS revenue FROM sales_daily "
                      "WHERE date >= date((SELECT MAX(date) FROM sales_daily), '-364 day') GROUP BY product_id", con)
    rev = rev.sort_values("revenue", ascending=False)
    rev["cum_share"] = rev.revenue.cumsum() / rev.revenue.sum()
    rev["abc_class"] = np.select([rev.cum_share <= 0.80, rev.cum_share <= 0.95], ["A", "B"], "C")
    plan = plan.merge(rev[["product_id", "revenue", "abc_class"]], on="product_id", how="left")
    print("\n=== Current risk flags ===")
    print(plan.risk_flag.value_counts().to_string())
    print("Series needing an order now:", int((plan.recommended_order_qty > 0).sum()))

    # 4) Persist + export for Power BI --------------------------------------
    fc = pd.concat([cal.assign(split="calibration"), test.assign(split="test"),
                    future.assign(split="next_week")], ignore_index=True)
    fc = fc[["series_id", "product_id", "region_id", "category", "week_start", "split", "units",
             "pred", "naive", "ma4", "snaive"]].rename(columns={"units": "actual", "pred": "forecast"})
    for name, df in [("forecasts", fc), ("inventory_plan", plan), ("policy_backtest", res)]:
        df.to_sql(name, con, if_exists="replace", index=False)
        df.to_csv(C.PBI_DIR / f"{name}.csv", index=False)
    for name in ("products", "regions", "suppliers"):
        pd.read_sql(f"SELECT * FROM {name}", con).to_csv(C.PBI_DIR / f"dim_{name}.csv", index=False)
    pd.read_sql("SELECT * FROM sales_daily", con).to_csv(C.PBI_DIR / "sales_daily.csv", index=False)
    overall.to_csv(C.OUT_DIR / "forecast_metrics.csv", index=False)
    summary.to_csv(C.OUT_DIR / "policy_summary.csv")
    con.close()
    print(f"\nExports written to {C.PBI_DIR}")


if __name__ == "__main__":
    main()
