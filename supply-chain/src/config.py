"""Central settings for the M5 Walmart-based supply-chain project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
M5_DIR = DATA_DIR / "m5"          # Put the three raw M5 CSV files here
OUT_DIR = ROOT / "outputs"
PBI_DIR = OUT_DIR / "powerbi"
DB_PATH = DATA_DIR / "supply_chain.db"

SEED = 42
# M5 has 30,490 item-store series. Start with the 50 highest-volume items
# across all 10 stores (500 series) so the full pipeline is practical on a laptop.
TOP_N_ITEMS = 50

TEST_WEEKS = 13
CAL_WEEKS = 13
SERVICE_LEVEL = 0.95
STOCKOUT_COVER_DAYS = 7
OVERSTOCK_COVER_DAYS = 45
NAIVE_ORDER_DAYS = 14
EOQ_MIN_DAYS = 7
EOQ_MAX_DAYS = 60

# Explicitly modelled assumptions: M5 does not provide inventory operations data.
DEFAULT_LEAD_TIME_MEAN = 7.0       # days
DEFAULT_LEAD_TIME_STD = 2.0        # days
DEFAULT_HOLDING_COST_RATE = 0.25   # annual fraction of estimated unit cost
DEFAULT_ORDERING_COST = 75.0       # currency units per replenishment order
UNIT_COST_FACTOR = 0.60            # estimated unit cost = 60% of average selling price
STOCKOUT_COST_FACTOR = 1.0         # lost contribution margin proxy in backtest
