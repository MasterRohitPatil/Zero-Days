"""Poisson zero-run test with per-SKU adaptive thresholds for Zero Days (RT-01).

KEY DESIGN DECISION — Per-SKU Adaptive Threshold N_i (NOT a Fixed Global N):
  A fixed rule like "flag any SKU with 7 consecutive zero-sales days" breaks in
  both directions:
    1. False-positive flood on slow movers: A product selling 0.15 units/day has
       P(0 sales for 7 days) = exp(-7 * 0.15) = 35% completely by normal luck!
       Across 200 slow SKUs, dozens hit 7 zero days every week and drown out
       the manager's 20-check daily budget.
    2. Slow detection on fast movers: A staple selling 4.0 units/day has
       P(0 sales for 3 days) = exp(-12) = 0.0006%. Waiting 7 days wastes 4 full
       days of lost sales before sending a manager to the shelf.

  Therefore, we compute N_i per SKU-store from its own expected daily rate:
      N_i = ceil(-ln(alpha) / rate_i)
  using alpha = 0.0005 to control multiple-hypothesis false alarms across
  800 SKUs per store (~0.4 spurious triggers/store/day before peer check).

RANKING PROBABILITY NOTE:
  Raw `p_zero_streak = exp(-lambda_streak)` is SMALL when a phantom is LIKELY
  (e.g. 0.0001 for a fast mover silent for 6 days) and LARGE when normal (0.70).
  Multiplying raw `p_zero_streak * rupees_at_risk` would rank the LEAST likely
  phantoms first. We convert `p_zero_streak` via Bayes' rule (with prior ~3%)
  into `phantom_prob = P(phantom | zero streak)`, which climbs smoothly toward
  1.0 as the zero run becomes impossible under normal demand.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ALPHA_SIGNIFICANCE, MIN_DAILY_RATE, PHANTOM_PRIOR  # noqa: E402


def adaptive_zero_threshold(
    expected_daily_rate: float,
    alpha: float = ALPHA_SIGNIFICANCE,
    min_days: int = 3,
) -> int:
    """Compute per-SKU consecutive zero-day threshold N_i from its own rate.

    Derived from Poisson(0; N * rate) <= alpha  =>  N >= -ln(alpha) / rate.
    """
    if expected_daily_rate <= 0.0:
        return 9999
    n_days = math.ceil(-math.log(alpha) / expected_daily_rate)
    return max(min_days, int(n_days))


def poisson_zero_streak_pvalue(expected_sales_over_streak: float) -> float:
    """Probability of observing 0 sales across the streak under normal demand."""
    lam = max(0.0, float(expected_sales_over_streak))
    return float(poisson.pmf(0, lam))


def bayesian_phantom_probability(
    p_zero_streak: float,
    prior: float = PHANTOM_PRIOR,
) -> float:
    """Convert Poisson tail probability into posterior P(phantom | zero streak).

    Under a true phantom stock-out, P(zero streak | phantom) ~ 1.0, while under
    normal demand, P(zero streak | normal) = exp(-expected_sales_over_streak).
    """
    p_z = min(1.0, max(1e-12, float(p_zero_streak)))
    denom = prior + (1.0 - prior) * p_z
    return float(prior / denom)


def evaluate_zero_streak(
    zero_streak_days: int,
    on_hand: int,
    expected_daily_rate: float,
    expected_sales_over_streak: float | None = None,
    alpha: float = ALPHA_SIGNIFICANCE,
    prior: float = PHANTOM_PRIOR,
    min_daily_rate: float = MIN_DAILY_RATE,
) -> dict[str, float | int | bool]:
    """Evaluate a single SKU-store candidate for a suspicious zero-sales run."""
    adaptive_n = adaptive_zero_threshold(expected_daily_rate, alpha=alpha)
    if expected_sales_over_streak is None:
        expected_sales_over_streak = max(0.0, expected_daily_rate) * max(0, zero_streak_days)

    p_zero = poisson_zero_streak_pvalue(expected_sales_over_streak)
    phantom_prob = bayesian_phantom_probability(p_zero, prior=prior)

    is_flagged = bool(
        on_hand > 0
        and expected_daily_rate >= min_daily_rate
        and zero_streak_days >= adaptive_n
        and p_zero <= alpha
    )
    if not is_flagged:
        phantom_prob = 0.0 if on_hand <= 0 else phantom_prob

    return {
        "is_flagged": is_flagged,
        "adaptive_n": adaptive_n,
        "p_zero_streak": p_zero,
        "phantom_prob": phantom_prob,
    }


def run_zero_streak_test(
    candidates_df: pd.DataFrame,
    alpha: float = ALPHA_SIGNIFICANCE,
    prior: float = PHANTOM_PRIOR,
    min_daily_rate: float = MIN_DAILY_RATE,
) -> pd.DataFrame:
    """Vectorized Poisson zero-streak test over all SKU-store rows for a day."""
    df = candidates_df.copy()

    # Use pre-streak deseasonalized rate (fallback to expected_daily_rate) for N_i
    rate_col = (
        "base_deseas_rate"
        if "base_deseas_rate" in df.columns
        else "expected_daily_rate"
    )
    rates = df[rate_col].to_numpy(dtype=np.float64)
    streaks = df["zero_streak_days"].to_numpy(dtype=np.int32)
    on_hand = df["on_hand"].to_numpy(dtype=np.int32)

    if "expected_sales_over_streak" in df.columns:
        lam_streak = np.maximum(0.0, df["expected_sales_over_streak"].to_numpy(dtype=np.float64))
    else:
        lam_streak = np.maximum(0.0, rates) * np.maximum(0, streaks)

    # Per-SKU adaptive threshold N_i = ceil(-ln(alpha) / rate_i)
    safe_rates = np.where(rates > 1e-6, rates, 1e-6)
    adaptive_n = np.where(
        rates > 1e-6,
        np.maximum(3, np.ceil(-math.log(alpha) / safe_rates)).astype(np.int32),
        9999,
    )

    p_zero_streak = poisson.pmf(0, lam_streak)
    p_zero_clipped = np.clip(p_zero_streak, 1e-12, 1.0)
    phantom_prob = prior / (prior + (1.0 - prior) * p_zero_clipped)

    is_flagged = (
        (on_hand > 0)
        & (rates >= min_daily_rate)
        & (streaks >= adaptive_n)
        & (p_zero_streak <= alpha)
    )

    df["adaptive_n"] = adaptive_n
    df["p_zero_streak"] = np.round(p_zero_streak, 6)
    df["phantom_prob"] = np.where(on_hand > 0, np.round(phantom_prob, 4), 0.0)
    df["is_flagged"] = is_flagged
    return df
