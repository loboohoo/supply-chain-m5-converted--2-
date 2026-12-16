# Walmart M5 Supply Chain & Inventory Optimization

Python · pandas · NumPy · scikit-learn · SQLite · Power BI

This project adapts the original synthetic supply-chain pipeline to the public **M5 Forecasting – Accuracy** retail dataset. It uses observed Walmart product-store sales and weekly selling prices for demand analysis and forecasting. It then combines those forecasts with clearly labelled operational assumptions to demonstrate inventory planning and policy backtesting.

> **Data integrity note:** M5 provides sales, prices and calendar information. It does not provide actual on-hand inventory, purchase costs, supplier lead times, ordering costs or holding costs. Those operational inputs are configurable assumptions in this project. Therefore, forecast results are based on public observed data, while inventory simulation results are scenario-based—not Walmart's actual inventory performance.

## 1. Download the real dataset

Source: [Kaggle – M5 Forecasting Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)

Accept the competition rules on Kaggle, download the files, and place these three CSVs in `data/m5/`:

- `sales_train_validation.csv`
- `calendar.csv`
- `sell_prices.csv`

The official dataset describes `sales_train_validation.csv` as daily unit sales by item and store (`d_1`–`d_1913`), `sell_prices.csv` as item/store/week prices, and `calendar.csv` as date metadata. The download is roughly 450 MB in total.

### Manual download

1. Open the Kaggle link above and sign in.
2. Accept the competition rules if prompted.
3. Download the dataset ZIP.
4. Extract the three required CSV files into `data/m5/`.

### Kaggle CLI (optional)

```bash
pip install kaggle
# Configure your Kaggle API token (kaggle.json) first.
mkdir -p data/m5
kaggle competitions download -c m5-forecasting-accuracy -p data/m5
unzip data/m5/m5-forecasting-accuracy.zip -d data/m5
```

Expected layout:

```text
supply-chain/
  data/
    m5/
      calendar.csv
      sales_train_validation.csv
      sell_prices.csv
```

Do not commit the raw M5 files or your Kaggle API token to GitHub.

## 2. Install and run

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py
```

The default configuration selects the **50 highest-volume items across all 10 stores** (up to 500 item-store series). This is a practical starting point for a laptop. Change `TOP_N_ITEMS` in `src/config.py` to increase coverage; set it to `3049` to attempt all item series, subject to available memory and compute.

The loader downcasts daily sales columns to `int16` before reshaping to reduce memory use. It removes incomplete boundary weeks so the weekly forecasting and daily policy simulation use full seven-day periods.

## 3. Pipeline

| Stage | File | What it does |
|---|---|---|
| Data ingestion | `src/m5_data.py` | Reads M5 sales, calendar and price files; selects items; reshapes sales to daily long format; writes SQLite tables |
| EDA | `src/eda.py` | Exports category, store, product and monthly summaries |
| Forecasting | `src/forecast.py` | Weekly demand forecasting with HistGradientBoosting and naive / moving-average / seasonal-naive baselines |
| Inventory | `src/inventory.py` | Safety stock, reorder point, EOQ, risk flags and daily lost-sales policy simulation |
| Orchestration | `run_pipeline.py` | Runs the complete workflow and exports Power BI-ready CSVs |

### Forecasting methodology

- Forecast target: weekly units sold for each product-store series.
- Features: recent demand lags, 52-week lag, rolling demand statistics, relative price and week-of-year seasonality.
- Evaluation: chronological calibration and test windows (13 weeks each); no random shuffle.
- Metrics: WAPE, RMSE and forecast bias.
- Baselines: last-week naive, 4-week moving average and seasonal naive.

M5's validation sales history is used for the time-based backtest. This is a project evaluation split, not the original competition leaderboard evaluation.

### Inventory methodology

The existing inventory logic is retained and adapted to item/store identifiers. It calculates:

- Safety stock using forecast error and assumed lead-time variability.
- Reorder point = expected lead-time demand + safety stock.
- EOQ = square root of (2 × annual demand × order cost / annual holding cost per unit).
- Daily lost-sales simulation to compare a simple baseline policy with the forecast-informed policy.

Assumptions are centralized in `src/config.py`:

- Mean supplier lead time: 7 days; standard deviation: 2 days.
- Estimated unit cost: 60% of median selling price.
- Annual holding-cost rate: 25% of estimated unit cost.
- Ordering cost: 75 currency units per order.
- Service-level target: 95%.

These values are illustrative placeholders. Replace them with verified operational data if available, and run sensitivity analysis before making business claims.

## 4. Outputs

After a successful run:

- `data/supply_chain.db` – SQLite database with `sales_daily`, `products`, `regions`, `suppliers`, `forecasts`, `inventory_plan`, and `policy_backtest` tables.
- `outputs/forecast_metrics.csv` – overall held-out forecast metrics.
- `outputs/policy_summary.csv` – policy comparison summary.
- `outputs/powerbi/` – CSV exports for Power BI, including:
  - `sales_daily.csv`
  - `forecasts.csv`
  - `inventory_plan.csv`
  - `policy_backtest.csv`
  - `dim_products.csv`, `dim_regions.csv`, `dim_suppliers.csv`
  - `eda_category_summary.csv`, `eda_store_summary.csv`, `eda_product_summary.csv`, `eda_monthly_trend.csv`

## 5. Power BI dashboard

Use **Get Data → Text/CSV** and load the CSVs from `outputs/powerbi/`.

Suggested relationships:

- `dim_products[product_id]` → `sales_daily[product_id]`, `forecasts[product_id]`, `inventory_plan[product_id]`, `policy_backtest[product_id]`
- `dim_regions[region_id]` → the corresponding `region_id` columns in those fact tables
- `dim_suppliers[supplier_id]` → `dim_products[supplier_id]`

Suggested report pages:

1. **Executive overview:** total units sold, estimated revenue, forecast WAPE, fill rate, stockout-risk item-store count, recommended order units.
2. **Demand analysis:** monthly trend, category/store comparison, top products, zero-sales share.
3. **Forecast performance:** actual vs forecast by week, model comparison, WAPE by category.
4. **Inventory recommendations:** item, store, on-hand estimate, days of cover, reorder point, recommended order quantity and risk flag.
5. **Policy simulation:** fill rate, stockout days, average inventory and total assumed cost by policy.

Example DAX measures (check names against the imported CSV columns):

```DAX
Stockout Risk Series =
CALCULATE(COUNTROWS(inventory_plan), inventory_plan[risk_flag] = "Stockout risk")

Overstock Series =
CALCULATE(COUNTROWS(inventory_plan), inventory_plan[risk_flag] = "Overstock")

Recommended Order Units = SUM(inventory_plan[recommended_order_qty])

Test WAPE % =
VAR T = FILTER(forecasts, forecasts[split] = "test")
RETURN DIVIDE(
    SUMX(T, ABS(forecasts[forecast] - forecasts[actual])),
    SUMX(T, forecasts[actual])
) * 100

Average Fill Rate % = AVERAGE(policy_backtest[fill_rate_pct])

Simulated Policy Cost = SUM(policy_backtest[total_cost])
```

## 6. Important limitations to explain in a report/interview

1. **Observed sales are not necessarily unconstrained demand.** If a product was out of stock, sales may understate true demand. The M5 files used here do not include daily inventory availability.
2. **Inventory parameters are assumed.** Supplier lead times, unit costs, ordering costs, holding costs and starting stock are not supplied by M5.
3. **No promotion flag is fabricated.** The current loader sets `promo_flag=0`; price variation is represented through `price_rel`. The calendar file is used to map day identifiers to dates and week identifiers. Extending the feature set with SNAP and event features is a sensible next improvement.
4. **Subset selection:** the default run uses the 50 highest-volume items, not all 3,049 items.
5. **Forecast scope:** the current model predicts one week ahead. A later enhancement could produce direct 28-day forecasts to match the original M5 challenge horizon.
6. **Backtest assumptions matter:** compare policies under several lead-time, holding-cost, stockout-cost and service-level scenarios. Do not present a simulated cost reduction as an observed Walmart saving.

## Citation

Howard, A., et al. (2020). *M5 Forecasting – Accuracy*. Kaggle. https://www.kaggle.com/competitions/m5-forecasting-accuracy
