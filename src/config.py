"""Central configuration, constants, and data schemas for Zero Days (RT-01).

Keeping all paths, hyperparameters, and column mappings here makes it
straightforward to swap the synthetic dataset for the organizer's real CSVs.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Repository root and standard directories
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR: Path = PROJECT_ROOT / "data"
SAMPLE_DIR: Path = DATA_DIR / "sample"
DOCS_DIR: Path = PROJECT_ROOT / "docs"

# Operational artifacts (never contain ground-truth labels)
DB_PATH: Path = DATA_DIR / "zero_days.db"
PANEL_PATH: Path = DATA_DIR / "daily_panel.npz"
EVAL_RESULTS_PATH: Path = DATA_DIR / "eval_results.json"

# Air-gapped evaluation-only label file (ONLY src/evaluate.py may read this)
GROUND_TRUTH_PATH: Path = DATA_DIR / "ground_truth_phantom.csv"

# Simulation dimensions (~18 months x 25 stores x 800 SKUs)
RANDOM_SEED: int = 42
START_DATE: str = "2025-01-01"
N_DAYS: int = 548
N_STORES: int = 25
N_SKUS: int = 800
N_CLUSTERS: int = 5

# Storage & evaluation horizons
RECENT_DB_DAYS: int = 90
EVAL_HORIZON_DAYS: int = 30

# Core detection & ranking parameters
BASELINE_WINDOW_DAYS: int = 56  # 8-week pre-streak rolling window
ALPHA_SIGNIFICANCE: float = 0.0005  # Multiple-testing-adjusted tail bar across 800 SKUs
PHANTOM_PRIOR: float = 0.03  # Base rate (~3% of store-SKU pairs)
MIN_DAILY_RATE: float = 0.10  # Ignore ultra-rare SKUs where long zero runs are normal
DAILY_CHECK_BUDGET: int = 20  # Hard manager shelf-check capacity per store-day

# Peer corroboration thresholds
PEER_WINDOW_MAX_DAYS: int = 14
PEER_WINDOW_MIN_DAYS: int = 3
DEMAND_DIP_SIBLING_RATIO: float = 0.50
DELISTED_PEER_RATIO: float = 0.25
PHANTOM_PEER_RATIO: float = 0.55
PHANTOM_SIBLING_RATIO: float = 0.60

# Documented schemas for plugging in real organizer datasets later
SCHEMA_STORES: tuple[str, ...] = (
    "store_id",
    "store_name",
    "size",
    "format",
    "city_tier",
    "cluster_id",
)
SCHEMA_SKUS: tuple[str, ...] = (
    "sku_id",
    "sku_name",
    "category",
    "unit_price",
    "margin_pct",
    "velocity_tier",
)
SCHEMA_SALES_INVENTORY: tuple[str, ...] = (
    "date",
    "store_id",
    "sku_id",
    "units_sold",
    "on_hand",
    "promo_flag",
    "holiday_flag",
)
SCHEMA_PROMO_CALENDAR: tuple[str, ...] = (
    "promo_id",
    "store_id",
    "category",
    "start_date",
    "end_date",
    "lift_multiplier",
)
