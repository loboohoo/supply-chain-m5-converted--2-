"""Weekly demand forecasting with gradient boosting vs simple baselines.

Setup: one-step-ahead (next-week) forecasts at product x region level, evaluated on a
strict time-based split. Features only use information available at the start of the
forecast week (lags, rolling stats, planned promo/price, calendar).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from src import config as C

FEATURES = ["lag1_r", "lag2_r", "lag3_r", "lag4_r", "lag52_r", "roll4_r", "rollstd4_r",
            "promo_share", "price_rel", "woy_sin", "woy_cos", "cat_code", "region_code"]


def load_weekly(con) -> pd.DataFrame:
    sales = pd.read_sql(
        "SELECT s.date, s.product_id, s.region_id, s.units_sold, s.price, s.promo_flag, "
        "p.category, p.unit_price FROM sales_daily s JOIN products p USING(product_id)",
        con, parse_dates=["date"])
    sales["week_start"] = sales["date"].dt.to_period("W-SUN").dt.start_time
    w = (sales.groupby(["product_id", "region_id", "category", "week_start"], as_index=False)
         .agg(units=("units_sold", "sum"), promo_share=("promo_flag", "mean"),
              price=("price", "mean"), unit_price=("unit_price", "first")))
    w["price_rel"] = w["price"] / w["unit_price"]
    w["series_id"] = w["product_id"] + "|" + w["region_id"]
    weeks = pd.DatetimeIndex(np.sort(w["week_start"].unique()))
    w["wk_idx"] = w["week_start"].map(pd.Series(range(len(weeks)), index=weeks))

    # append one future week (promo unknown -> assume none, list price)
    last = w[w.wk_idx == w.wk_idx.max()].copy()
    last["wk_idx"] += 1
    last["week_start"] += pd.Timedelta(days=7)
    last["units"] = np.nan
    last["promo_share"] = 0.0
    last["price"] = last["unit_price"]
    last["price_rel"] = 1.0
    w = pd.concat([w, last], ignore_index=True)
    w["cat_code"] = w["category"].astype("category").cat.codes
    w["region_code"] = w["region_id"].astype("category").cat.codes
    return w.sort_values(["series_id", "wk_idx"]).reset_index(drop=True)


def add_features(w: pd.DataFrame) -> pd.DataFrame:
    w = w.copy()
    g = w.groupby("series_id")["units"]
    for k in (1, 2, 3, 4):
        w[f"lag{k}"] = g.shift(k)
    w["lag52"] = g.shift(52)
    prev = g.shift(1)
    w["_prev"] = prev
    gp = w.groupby("series_id")["_prev"]
    w["roll4"] = gp.transform(lambda x: x.rolling(4, min_periods=2).mean())
    w["roll13"] = gp.transform(lambda x: x.rolling(13, min_periods=6).mean())
    w["rollstd4"] = gp.transform(lambda x: x.rolling(4, min_periods=2).std())
    w["base"] = w["roll13"].clip(lower=1.0)          # scale so one model fits all series
    for c in ("lag1", "lag2", "lag3", "lag4", "lag52", "roll4", "rollstd4"):
        w[f"{c}_r"] = w[c] / w["base"]
    woy = w["week_start"].dt.isocalendar().week.astype(float)
    w["woy_sin"] = np.sin(2 * np.pi * woy / 52)
    w["woy_cos"] = np.cos(2 * np.pi * woy / 52)
    # baselines
    w["naive"] = w["lag1"]
    w["ma4"] = w["roll4"]
    w["snaive"] = w["lag52"].fillna(w["lag1"])
    return w


def fit_predict(wf: pd.DataFrame, pred_start: int, pred_end: int) -> pd.DataFrame:
    """Train on weeks < pred_start, predict weeks in [pred_start, pred_end)."""
    train = wf[(wf.wk_idx < pred_start) & wf.units.notna() & wf.base.notna()]
    test = wf[(wf.wk_idx >= pred_start) & (wf.wk_idx < pred_end) & wf.base.notna()].copy()
    model = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
        l2_regularization=1.0, random_state=C.SEED)
    model.fit(train[FEATURES], train["units"] / train["base"])
    test["pred"] = np.clip(model.predict(test[FEATURES]) * test["base"], 0, None)
    return test


def metrics(df: pd.DataFrame, cols=("pred", "naive", "ma4", "snaive")) -> pd.DataFrame:
    d = df.dropna(subset=list(cols) + ["units"])
    rows = []
    for c in cols:
        err = d[c] - d["units"]
        rows.append({"model": c,
                     "WAPE_%": 100 * err.abs().sum() / d["units"].sum(),
                     "RMSE": float(np.sqrt((err ** 2).mean())),
                     "bias_%": 100 * err.sum() / d["units"].sum()})
    return pd.DataFrame(rows).replace({"model": {"pred": "gradient_boosting"}})


def run_forecasts(con):
    w = add_features(load_weekly(con))
    n = int(w.loc[w.units.notna(), "wk_idx"].max()) + 1          # number of real weeks
    t0, c0 = n - C.TEST_WEEKS, n - C.TEST_WEEKS - C.CAL_WEEKS
    cal = fit_predict(w, c0, t0)          # calibration: gives forecast-error sigma
    test = fit_predict(w, t0, n)          # honest out-of-sample evaluation
    future = fit_predict(w, n, n + 1)     # model trained on all data -> next-week forecast
    return w, cal, test, future, (c0, t0, n)
