"""Unit tests for cross-store and cross-SKU peer corroboration."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.peer_check import classify_root_cause, run_peer_check  # noqa: E402


def test_category_demand_dip_downgraded_from_phantom() -> None:
    """Category-wide slump must be classified as `demand_dip`, not `phantom`."""
    tag = classify_root_cause(
        peer_store_ratio=0.25,
        sibling_sku_ratio=0.18,
        active_peer_stores=4,
        active_siblings=10,
    )
    assert tag == "demand_dip"


def test_chain_wide_delisting_classified_as_delisted() -> None:
    """SKU flat across cluster stores while siblings sell normally -> `delisted`."""
    tag = classify_root_cause(
        peer_store_ratio=0.05,
        sibling_sku_ratio=0.96,
        active_peer_stores=4,
        active_siblings=10,
    )
    assert tag == "delisted"


def test_store_specific_anomaly_confirmed_as_phantom() -> None:
    """Peers and category siblings both selling normally -> `phantom`."""
    tag = classify_root_cause(
        peer_store_ratio=0.95,
        sibling_sku_ratio=0.98,
        active_peer_stores=4,
        active_siblings=10,
    )
    assert tag == "phantom"


def test_borderline_low_signal_classified_as_uncertain() -> None:
    """Insufficient active peers/siblings should yield `uncertain`."""
    tag = classify_root_cause(
        peer_store_ratio=0.45,
        sibling_sku_ratio=0.80,
        active_peer_stores=1,
        active_siblings=4,
    )
    assert tag == "uncertain"


def test_run_peer_check_end_to_end_on_synthetic_panel() -> None:
    """Verify full peer_check pipeline separates phantom vs demand_dip."""
    n_days, n_stores, n_skus = 10, 4, 5
    store_ids = np.array([f"STR-0{i + 1}" for i in range(n_stores)])
    sku_ids = np.array([f"SKU-000{i + 1}" for i in range(n_skus)])

    stores_df = pd.DataFrame(
        {"store_id": store_ids, "cluster_id": [0, 0, 0, 0]}
    )
    skus_df = pd.DataFrame(
        {"sku_id": sku_ids, "category": ["Beverages"] * n_skus}
    )

    units_sold = np.full((n_days, n_stores, n_skus), 4, dtype=np.int16)
    on_hand = np.full((n_days, n_stores, n_skus), 20, dtype=np.int16)
    expected_rate = np.full((n_days, n_stores, n_skus), 4.0, dtype=np.float32)

    # Case A: Store 0, SKU 0 is a store-only phantom (peers & siblings still sell 4/day)
    units_sold[:, 0, 0] = 0

    # Case B: Store 1 experiences a category-wide demand dip (all Beverages drop to 0)
    units_sold[:, 1, :] = 0

    flagged_df = pd.DataFrame(
        [
            {"store_id": "STR-01", "sku_id": "SKU-0001", "zero_streak_days": 8},
            {"store_id": "STR-02", "sku_id": "SKU-0002", "zero_streak_days": 8},
        ]
    )

    out = run_peer_check(
        flagged_df=flagged_df,
        units_sold=units_sold,
        on_hand=on_hand,
        expected_rate_tensor=expected_rate,
        stores_df=stores_df,
        skus_df=skus_df,
        store_ids=store_ids,
        sku_ids=sku_ids,
        day_idx=n_days - 1,
    )

    assert out.loc[out["store_id"] == "STR-01", "root_cause"].iloc[0] == "phantom"
    assert out.loc[out["store_id"] == "STR-02", "root_cause"].iloc[0] == "demand_dip"
