"""Unit tests for value ranker and 20-check/day/store budget constraint."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ranker import rank_daily_alerts  # noqa: E402


def _make_candidates(n_per_store_day: int, stores: list[str], dates: list[str]) -> pd.DataFrame:
    rows = []
    for d in dates:
        for s in stores:
            for k in range(n_per_store_day):
                rows.append(
                    {
                        "date": d,
                        "store_id": s,
                        "sku_id": f"SKU-{k + 1:04d}",
                        "on_hand": 5 + (k % 15),
                        "unit_price": 50.0 + k * 10.0,
                        "expected_daily_rate": 2.0,
                        "zero_streak_days": 6,
                        "phantom_prob": 0.96,
                        "root_cause": "phantom",
                        "peer_store_ratio": 0.92,
                        "sibling_sku_ratio": 0.95,
                    }
                )
    return pd.DataFrame(rows)


def test_budget_of_20_respected_per_store_day() -> None:
    """Ranker must strictly cap output at 20 rows per (date, store_id)."""
    df = _make_candidates(
        n_per_store_day=45,
        stores=["STR-01", "STR-02"],
        dates=["2026-07-01", "2026-07-02"],
    )
    ranked = rank_daily_alerts(df, daily_budget=20)
    counts = ranked.groupby(["date", "store_id"]).size()
    assert len(counts) == 4
    assert (counts == 20).all()

    # Ranks must run 1..20 within every store-day and priority_score must be non-increasing
    for _, grp in ranked.groupby(["date", "store_id"]):
        assert grp["rank"].tolist() == list(range(1, 21))
        scores = grp["priority_score"].tolist()
        assert scores == sorted(scores, reverse=True)


def test_suppressed_root_causes_excluded_from_actionable_list() -> None:
    """demand_dip and delisted items must not consume manager check budget."""
    df = _make_candidates(n_per_store_day=5, stores=["STR-01"], dates=["2026-07-02"])
    df.loc[0, "root_cause"] = "demand_dip"
    df.loc[1, "root_cause"] = "delisted"

    ranked = rank_daily_alerts(df, daily_budget=20)
    assert len(ranked) == 3
    assert set(ranked["root_cause"]).issubset({"phantom", "uncertain"})
    assert ranked["reason"].str.len().min() > 15
