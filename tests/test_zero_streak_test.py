"""Unit tests for adaptive Poisson zero-streak detection."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.zero_streak_test import (  # noqa: E402
    adaptive_zero_threshold,
    bayesian_phantom_probability,
    evaluate_zero_streak,
    run_zero_streak_test,
)


def test_slow_mover_legitimate_zero_days_not_flagged() -> None:
    """A slow-moving SKU with normal 5-day zero-sales streak must NOT be flagged."""
    res = evaluate_zero_streak(
        zero_streak_days=5,
        on_hand=10,
        expected_daily_rate=0.12,
    )
    assert res["adaptive_n"] > 5
    assert res["is_flagged"] is False


def test_fast_mover_same_zero_days_is_flagged() -> None:
    """A fast-moving SKU silent for 5 days while stocked IS flagged with high prob."""
    res = evaluate_zero_streak(
        zero_streak_days=5,
        on_hand=10,
        expected_daily_rate=3.0,
    )
    assert res["adaptive_n"] <= 5
    assert res["is_flagged"] is True
    assert res["phantom_prob"] > 0.90


def test_zero_on_hand_stock_is_never_flagged() -> None:
    """Known out-of-stock SKUs (on_hand == 0) are never phantom candidates."""
    res = evaluate_zero_streak(
        zero_streak_days=10,
        on_hand=0,
        expected_daily_rate=4.0,
    )
    assert res["is_flagged"] is False
    assert res["phantom_prob"] == 0.0


def test_adaptive_threshold_decreases_with_velocity() -> None:
    """Faster-selling SKUs must require fewer zero days to trigger."""
    slow_n = adaptive_zero_threshold(0.15)
    med_n = adaptive_zero_threshold(1.0)
    fast_n = adaptive_zero_threshold(4.0)
    assert slow_n > med_n > fast_n


def test_bayesian_prob_increases_as_poisson_tail_shrinks() -> None:
    """Fix check: smaller P(zero streak) must yield HIGHER phantom probability."""
    p_normal = bayesian_phantom_probability(0.60)
    p_suspicious = bayesian_phantom_probability(0.0001)
    assert p_suspicious > p_normal
    assert p_suspicious > 0.99


def test_vectorized_dataframe_matches_slow_vs_fast_behavior() -> None:
    df = pd.DataFrame(
        [
            {"sku_id": "SLOW-1", "on_hand": 12, "zero_streak_days": 6, "base_deseas_rate": 0.12, "expected_daily_rate": 0.12, "expected_sales_over_streak": 0.72},
            {"sku_id": "FAST-1", "on_hand": 12, "zero_streak_days": 6, "base_deseas_rate": 2.50, "expected_daily_rate": 2.50, "expected_sales_over_streak": 15.0},
        ]
    )
    out = run_zero_streak_test(df)
    assert bool(out.loc[out["sku_id"] == "SLOW-1", "is_flagged"].iloc[0]) is False
    assert bool(out.loc[out["sku_id"] == "FAST-1", "is_flagged"].iloc[0]) is True
