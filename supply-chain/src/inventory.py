"""Inventory optimisation: safety stock, reorder point, EOQ, and a policy back-test."""
import math
import numpy as np
import pandas as pd
from statistics import NormalDist
from src import config as C

Z = NormalDist().inv_cdf(C.SERVICE_LEVEL)


def policy_params(d_daily, sigma_week, lt_mean, lt_std, annual_demand, order_cost, hold_cost):
    """Return safety stock, reorder point, EOQ (all vectorised).

    sigma_week : std of weekly forecast error (units)
    Safety stock = z * sqrt( (L/7)*sigma_week^2 + d^2 * sigma_L^2 )
    Reorder pt   = d*L + safety stock
    EOQ          = sqrt(2*D*S/H)
    """
    sigma_lt = np.sqrt((lt_mean / 7.0) * sigma_week ** 2 + (d_daily ** 2) * lt_std ** 2)
    ss = Z * sigma_lt
    rop = d_daily * lt_mean + ss
    eoq = np.sqrt(2.0 * annual_demand * order_cost / hold_cost)
    return ss, rop, eoq


def load_meta(con) -> pd.DataFrame:
    m = pd.read_sql(
        "SELECT p.product_id, p.product_name, p.category, p.unit_price, p.unit_cost, "
        "p.holding_cost_rate, p.ordering_cost, p.supplier_id, s.lead_time_mean, s.lead_time_std "
        "FROM products p JOIN suppliers s USING(supplier_id)", con)
    m["holding_cost_unit_year"] = m["holding_cost_rate"] * m["unit_cost"]
    return m


def _simulate(demand, s_week, q_week, lt_draws, init_oh, hold_day, order_cost, margin):
    """Daily (s, Q) simulation with lost sales. Returns metrics + end state."""
    oh, pipeline = float(init_oh), []
    T = len(demand)
    sold_tot = lost_tot = inv_sum = 0.0
    orders = stockout_days = k = 0
    for t in range(T):
        arrived = sum(q for a, q in pipeline if a <= t)
        pipeline = [(a, q) for a, q in pipeline if a > t]
        oh += arrived
        d = demand[t]
        sold = min(oh, d)
        lost = d - sold
        oh -= sold
        sold_tot += sold
        lost_tot += lost
        stockout_days += lost > 0
        pos = oh + sum(q for _, q in pipeline)
        w = t // 7
        if pos <= s_week[w]:
            n = math.ceil((s_week[w] + 1 - pos) / q_week[w])
            lt = max(1, int(round(lt_draws[k % len(lt_draws)])))
            k += 1
            pipeline.append((t + lt, n * q_week[w]))
            orders += 1
        inv_sum += oh
    holding = inv_sum * hold_day
    ordering = orders * order_cost
    stockout = lost_tot * margin
    return {
        "fill_rate_pct": 100 * sold_tot / max(sold_tot + lost_tot, 1e-9),
        "stockout_days": int(stockout_days), "avg_inventory": inv_sum / T, "orders": orders,
        "holding_cost": holding, "ordering_cost": ordering, "stockout_cost": stockout,
        "total_cost": holding + ordering + stockout,
        "on_hand_end": oh, "on_order_end": sum(q for _, q in pipeline),
    }


def backtest(con, w, cal, test, t0, n_weeks):
    """Compare naive vs optimised policy on the held-out test weeks (no leakage)."""
    meta = load_meta(con)
    sig = (cal.assign(err=cal.units - cal.pred).groupby("series_id")["err"]
           .apply(lambda e: float(np.sqrt(np.mean(e ** 2)))).rename("sigma_week"))

    real = w[w.units.notna()]
    hist = real[real.wk_idx < t0]
    d_hist = (hist[hist.wk_idx >= t0 - 8].groupby("series_id")["units"].mean() / 7).rename("d_hist")
    annual = (hist[hist.wk_idx >= t0 - 52].groupby("series_id")["units"].mean() * 52).rename("annual")

    sales = pd.read_sql("SELECT date, product_id, region_id, units_sold FROM sales_daily", con,
                        parse_dates=["date"])
    start_date = w.loc[w.wk_idx == t0, "week_start"].iloc[0]
    sales = sales[sales.date >= start_date]
    sales["series_id"] = sales["product_id"] + "|" + sales["region_id"]
    daily = sales.pivot(index="series_id", columns="date", values="units_sold")

    pred_w = test.pivot(index="series_id", columns="wk_idx", values="pred")
    base = (w[["series_id", "product_id", "region_id"]].drop_duplicates()
            .merge(meta, on="product_id").set_index("series_id"))
    base = base.join(sig).join(d_hist).join(annual)

    rows = []
    for i, (sid, r) in enumerate(base.iterrows()):
        demand = daily.loc[sid].values
        d_h, L, Ls = r.d_hist, r.lead_time_mean, r.lead_time_std
        hold_day = r.holding_cost_unit_year / 365.0
        margin = r.unit_price - r.unit_cost
        rng = np.random.default_rng(C.SEED + i)
        lt_draws = rng.normal(L, Ls, 200)                  # same draws for both policies
        init = d_h * (L + C.NAIVE_ORDER_DAYS)

        # naive: reorder at average lead-time demand (no safety stock), fixed 14-day order
        s_naive = np.full(C.TEST_WEEKS, d_h * L)
        q_naive = np.full(C.TEST_WEEKS, max(1.0, d_h * C.NAIVE_ORDER_DAYS))

        # optimised: weekly-updated forecast + safety stock, EOQ order size
        d_w = np.clip(pred_w.loc[sid].values, 0, None) / 7.0
        ss, rop, eoq = policy_params(d_w, r.sigma_week, L, Ls, r.annual, r.ordering_cost,
                                     r.holding_cost_unit_year)
        q_opt = np.clip(eoq, C.EOQ_MIN_DAYS * d_h, C.EOQ_MAX_DAYS * d_h).clip(min=1.0)
        q_opt = np.full(C.TEST_WEEKS, float(np.mean(q_opt)))
        for name, s_arr, q_arr in (("naive", s_naive, q_naive), ("optimized", rop, q_opt)):
            res = _simulate(demand, s_arr, np.ceil(q_arr), lt_draws, init, hold_day,
                            r.ordering_cost, margin)
            rows.append({"series_id": sid, "product_id": r.product_id, "region_id": r.region_id,
                         "category": r.category, "policy": name, **res})
    return pd.DataFrame(rows), base


def summarise_backtest(res: pd.DataFrame) -> pd.DataFrame:
    g = res.groupby("policy")
    out = pd.DataFrame({
        "avg_fill_rate_pct": g["fill_rate_pct"].mean(),
        "stockout_days": g["stockout_days"].sum(),
        "avg_inventory_units": g["avg_inventory"].sum(),
        "orders": g["orders"].sum(),
        "holding_cost": g["holding_cost"].sum(),
        "ordering_cost": g["ordering_cost"].sum(),
        "stockout_cost": g["stockout_cost"].sum(),
        "total_cost": g["total_cost"].sum(),
    })
    return out.round(1)


def build_plan(con, w, test, future, base, daily_end_state: pd.DataFrame) -> pd.DataFrame:
    """Current-state reorder plan: ROP, safety stock, EOQ, risk flag, recommended order."""
    sigma_w = (test.assign(err=test.units - test.pred).groupby("series_id")["err"]
               .apply(lambda e: float(np.sqrt(np.mean(e ** 2)))).rename("sigma_week"))
    fut = future.set_index("series_id")["pred"].rename("forecast_next_week")
    real = w[w.units.notna()]
    n = int(real.wk_idx.max()) + 1
    annual = (real[real.wk_idx >= n - 52].groupby("series_id")["units"].mean() * 52).rename("annual")

    p = base[["product_id", "region_id", "category", "unit_price", "unit_cost", "ordering_cost",
              "holding_cost_unit_year", "lead_time_mean", "lead_time_std"]].join(
        [sigma_w, fut, annual, daily_end_state])
    p["d_daily"] = (p["forecast_next_week"] / 7.0).clip(lower=0.01)
    p["safety_stock"], p["reorder_point"], p["eoq"] = policy_params(
        p.d_daily, p.sigma_week, p.lead_time_mean, p.lead_time_std, p.annual,
        p.ordering_cost, p.holding_cost_unit_year)
    p["order_qty"] = np.ceil(np.clip(p.eoq, C.EOQ_MIN_DAYS * p.d_daily, C.EOQ_MAX_DAYS * p.d_daily).clip(lower=1))
    p["inventory_position"] = p.on_hand_end + p.on_order_end
    p["days_cover_on_hand"] = p.on_hand_end / p.d_daily
    need = p.inventory_position <= p.reorder_point
    p["recommended_order_qty"] = np.where(
        need, np.ceil((p.reorder_point + 1 - p.inventory_position) / p.order_qty) * p.order_qty, 0)
    p["risk_flag"] = np.select(
        [p.days_cover_on_hand < C.STOCKOUT_COVER_DAYS, p.days_cover_on_hand > C.OVERSTOCK_COVER_DAYS],
        ["Stockout risk", "Overstock"], default="OK")
    return p.reset_index()
