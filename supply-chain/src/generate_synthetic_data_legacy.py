"""Generate a realistic synthetic retail supply chain dataset into SQLite.

Real retail datasets (M5, Favorita, ...) usually have sales but NOT supplier lead
times, costs or stock levels. This generator produces:
  * 40 products in 6 categories x 4 regions, 3 years of daily sales
  * weekly + yearly seasonality, product trends, promotions, overdispersed noise
  * suppliers with lead-time mean and variability
Observed sales are treated as true demand (no stockout censoring).
"""
import sqlite3
import numpy as np
import pandas as pd
from src import config as C

# name: (n_products, median daily demand, (price min, price max), yearly amplitude, peak day-of-year)
CATEGORIES = {
    "Beverages": (8, 30, (1.5, 6), 0.25, 200),
    "Snacks": (8, 25, (1.0, 5), 0.10, 340),
    "Dairy": (6, 35, (1.2, 8), 0.05, 180),
    "Household": (6, 15, (3, 25), 0.05, 90),
    "Personal Care": (6, 12, (4, 30), 0.08, 60),
    "Seasonal": (6, 10, (5, 40), 0.80, 350),
}
REGIONS = {"North": 0.80, "South": 1.20, "East": 1.00, "West": 1.10}
DOW = np.array([0.90, 0.90, 0.95, 1.00, 1.10, 1.25, 0.90])  # Mon..Sun
SUPPLIER_LT = [(3, 0.5), (5, 1.0), (7, 1.5), (9, 2.0), (12, 2.5), (14, 3.0)]  # (mean, std) days


def generate(seed: int = C.SEED) -> None:
    rng = np.random.default_rng(seed)
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)

    suppliers = pd.DataFrame(
        [{"supplier_id": f"S{i+1}", "supplier_name": f"Supplier {i+1}",
          "lead_time_mean": m, "lead_time_std": s}
         for i, (m, s) in enumerate(SUPPLIER_LT)]
    )
    regions = pd.DataFrame({"region_id": [f"R{i+1}" for i in range(len(REGIONS))],
                            "region_name": list(REGIONS)})

    prods, meta = [], {}
    n = 0
    for cat, (cnt, med, (pmin, pmax), amp, peak) in CATEGORIES.items():
        for _ in range(cnt):
            n += 1
            price = round(float(rng.uniform(pmin, pmax)), 2)
            pid = f"P{n:03d}"
            prods.append({
                "product_id": pid, "product_name": f"{cat} item {n:02d}", "category": cat,
                "supplier_id": rng.choice(suppliers.supplier_id),
                "unit_price": price, "unit_cost": round(price * 0.6, 2),
                "holding_cost_rate": round(float(rng.uniform(0.18, 0.28)), 3),   # per year
                "ordering_cost": round(float(rng.uniform(40, 120)), 2),          # per order
            })
            meta[pid] = (med, amp, peak)
    products = pd.DataFrame(prods)

    dates = pd.date_range(C.START_DATE, periods=C.N_DAYS, freq="D")
    doy = dates.dayofyear.values
    dow = dates.dayofweek.values
    t_years = np.arange(C.N_DAYS) / 365.0
    n_weeks = C.N_DAYS // 7

    frames = []
    for _, p in products.iterrows():
        med, amp, peak = meta[p.product_id]
        base = float(rng.lognormal(np.log(med), 0.5))
        trend = float(rng.uniform(-0.05, 0.15))
        for rid, (rname, rmult) in zip(regions.region_id, REGIONS.items()):
            promo_week = rng.random(n_weeks) < 0.10
            promo = np.repeat(promo_week, 7).astype(int)
            lam = (base * rmult * (1 + trend * t_years) * DOW[dow]
                   * (1 + amp * np.cos(2 * np.pi * (doy - peak) / 365))
                   * np.where(promo == 1, 1.4, 1.0))
            demand = rng.poisson(lam * rng.gamma(10, 1 / 10, size=C.N_DAYS))
            frames.append(pd.DataFrame({
                "date": dates.strftime("%Y-%m-%d"), "product_id": p.product_id, "region_id": rid,
                "units_sold": demand,
                "price": np.where(promo == 1, round(p.unit_price * 0.85, 2), p.unit_price),
                "promo_flag": promo,
            }))
    sales = pd.concat(frames, ignore_index=True)

    with sqlite3.connect(C.DB_PATH) as con:
        for name, df in [("suppliers", suppliers), ("regions", regions),
                         ("products", products), ("sales_daily", sales)]:
            df.to_sql(name, con, if_exists="replace", index=False)
        con.execute("CREATE INDEX IF NOT EXISTS ix_sales ON sales_daily(product_id, region_id, date)")
    print(f"Generated {len(products)} products x {len(regions)} regions x {C.N_DAYS} days "
          f"= {len(sales):,} sales rows -> {C.DB_PATH}")


if __name__ == "__main__":
    generate()
