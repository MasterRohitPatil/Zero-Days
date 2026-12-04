"""Demand baseline model for Zero Days (RT-01).

Computes an 8-week (56-day) rolling expected daily sales rate for every
(store, SKU) pair, adjusted for:
  1. Weekday seasonality (Mon-Sun shopping traffic differences)
  2. Monthly / annual seasonality
  3. Store-category promotional lift
  4. Retail holiday demand spikes

Critical design detail — Pre-streak baseline anchoring:
  If a phantom stock-out has kept sales at zero for 14+ days, a naive trailing
  56-day average gets dragged down toward zero, causing the detector to assume
  the SKU is naturally slow and stop flagging it ("baseline contamination").
  We prevent this by anchoring the 56-day window to end immediately BEFORE the
  current zero-sales streak began, and by excluding legitimate zero-stock days
  (`on_hand <= 0`) from the denominator.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BASELINE_WINDOW_DAYS  # noqa: E402


@dataclass
class SeasonalContext:
    """Data-estimated multiplicative calendar factors up to a reference day."""

    cal_adj: np.ndarray  # shape (T, S, I) float32
    dow_mult: np.ndarray  # shape (7,) float32
    month_mult: np.ndarray  # shape (13,) float32 (1-indexed)
    promo_lift: float
    holiday_lift: float


def compute_expected_rate(
    historical_sales: np.ndarray,
    historical_on_hand: np.ndarray,
    dow_factor: float = 1.0,
    season_factor: float = 1.0,
    promo_factor: float = 1.0,
    holiday_factor: float = 1.0,
    window_days: int = BASELINE_WINDOW_DAYS,
) -> float:
    """Scalar helper to compute expected daily rate for a single SKU-store series.

    Excludes out-of-stock days (`on_hand <= 0`) and trims to the pre-streak
    window so prolonged phantom stock-outs do not contaminate the baseline.
    """
    sales = np.asarray(historical_sales, dtype=np.float64)
    on_hand = np.asarray(historical_on_hand, dtype=np.float64)
    if sales.size == 0:
        return 0.0

    # Locate trailing zero-sales streak while on_hand > 0
    streak = 0
    for s_val, oh_val in zip(sales[::-1], on_hand[::-1]):
        if s_val == 0 and oh_val > 0:
            streak += 1
        else:
            break

    end_idx = max(1, len(sales) - streak)
    start_idx = max(0, end_idx - window_days)
    win_sales = sales[start_idx:end_idx]
    win_oh = on_hand[start_idx:end_idx]

    in_stock_mask = win_oh > 0
    if not np.any(in_stock_mask):
        return 0.0

    base_rate = float(np.mean(win_sales[in_stock_mask]))
    return base_rate * dow_factor * season_factor * promo_factor * holiday_factor


def estimate_seasonal_context(
    dates: pd.DatetimeIndex,
    units_sold: np.ndarray,
    on_hand: np.ndarray,
    promo_flag: np.ndarray,
    holiday_flag: np.ndarray,
    max_day_idx: int,
) -> SeasonalContext:
    """Estimate weekday, monthly, promo, and holiday multipliers from history."""
    t_end = max_day_idx + 1
    hist_start = max(0, t_end - 365)

    h_sales = units_sold[hist_start:t_end].astype(np.float64)
    h_oh = on_hand[hist_start:t_end] > 0
    h_promo = promo_flag[hist_start:t_end] > 0
    h_holiday = holiday_flag[hist_start:t_end] > 0
    h_dates = dates[hist_start:t_end]

    # Clean non-promo, non-holiday, in-stock observations for calendar baseline
    clean_mask = h_oh & (~h_promo) & (~h_holiday[:, None, None])
    clean_day_sum = np.where(clean_mask, h_sales, 0.0).sum(axis=(1, 2))
    clean_day_cnt = clean_mask.sum(axis=(1, 2))

    global_mean = float(clean_day_sum.sum() / max(1, clean_day_cnt.sum()))
    global_mean = max(global_mean, 1e-6)

    # Weekday multipliers (0=Mon .. 6=Sun)
    dow_vals = h_dates.dayofweek.to_numpy()
    dow_mult = np.ones(7, dtype=np.float32)
    for d in range(7):
        d_mask = dow_vals == d
        cnt = int(clean_day_cnt[d_mask].sum())
        if cnt > 0:
            dow_mult[d] = float((clean_day_sum[d_mask].sum() / cnt) / global_mean)
    dow_mult /= float(np.mean(dow_mult))

    # Monthly seasonality multipliers with mild shrinkage toward 1.0
    month_vals = h_dates.month.to_numpy()
    month_mult = np.ones(13, dtype=np.float32)
    for m in range(1, 13):
        m_mask = month_vals == m
        cnt = int(clean_day_cnt[m_mask].sum())
        if cnt > 0:
            raw_m = float((clean_day_sum[m_mask].sum() / cnt) / global_mean)
            # Shrink lightly so sparse months stay stable
            weight = cnt / (cnt + 50_000.0)
            month_mult[m] = weight * raw_m + (1.0 - weight) * 1.0

    # Promo lift factor
    promo_in_stock = h_oh & h_promo & (~h_holiday[:, None, None])
    if np.any(promo_in_stock):
        promo_mean = float(h_sales[promo_in_stock].mean())
        promo_lift = float(np.clip(promo_mean / global_mean, 1.0, 2.5))
    else:
        promo_lift = 1.4

    # Holiday lift factor
    hol_in_stock = h_oh & h_holiday[:, None, None]
    if np.any(hol_in_stock):
        hol_mean = float(h_sales[hol_in_stock].mean())
        holiday_lift = float(np.clip(hol_mean / global_mean, 1.0, 2.5))
    else:
        holiday_lift = 1.5

    # Construct full calendar adjustment array up to t_end
    all_dates = dates[:t_end]
    d_dow = dow_mult[all_dates.dayofweek.to_numpy()][:, None, None]
    d_mon = month_mult[all_dates.month.to_numpy()][:, None, None]
    d_hol = np.where(holiday_flag[:t_end][:, None, None] > 0, holiday_lift, 1.0).astype(np.float32)
    d_prm = np.where(promo_flag[:t_end] > 0, promo_lift, 1.0).astype(np.float32)

    cal_adj = (d_dow * d_mon * d_hol * d_prm).astype(np.float32)
    return SeasonalContext(
        cal_adj=cal_adj,
        dow_mult=dow_mult,
        month_mult=month_mult,
        promo_lift=promo_lift,
        holiday_lift=holiday_lift,
    )


def compute_zero_streaks(
    units_sold: np.ndarray,
    on_hand: np.ndarray,
    day_idx: int,
    max_lookback: int = 60,
) -> np.ndarray:
    """Compute consecutive zero-sales days while `on_hand > 0` ending at `day_idx`."""
    t_start = max(0, day_idx - max_lookback + 1)
    zero_and_stocked = (units_sold[t_start : day_idx + 1] == 0) & (
        on_hand[t_start : day_idx + 1] > 0
    )
    rev = zero_and_stocked[::-1]
    all_true = np.all(rev, axis=0)
    first_false = np.argmax(~rev, axis=0)
    streaks = np.where(all_true, rev.shape[0], first_false).astype(np.int32)
    return streaks


def compute_baselines_for_day(
    dates: pd.DatetimeIndex,
    units_sold: np.ndarray,
    on_hand: np.ndarray,
    promo_flag: np.ndarray,
    holiday_flag: np.ndarray,
    store_ids: np.ndarray,
    sku_ids: np.ndarray,
    day_idx: int,
    seasonal_ctx: SeasonalContext | None = None,
    window_days: int = BASELINE_WINDOW_DAYS,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Compute pre-streak 8-week baselines and current zero streaks for `day_idx`.

    Returns:
      - DataFrame with one row per (store_id, sku_id) containing:
          date, store_id, sku_id, on_hand, units_sold, zero_streak_days,
          base_deseas_rate, expected_daily_rate, expected_sales_over_streak,
          promo_flag, holiday_flag
      - expected_rate_tensor: shape (day_idx + 1, n_stores, n_skus) of expected
        daily rates (used downstream by peer_check.py for peer/sibling ratios).
    """
    if seasonal_ctx is None:
        seasonal_ctx = estimate_seasonal_context(
            dates=dates,
            units_sold=units_sold,
            on_hand=on_hand,
            promo_flag=promo_flag,
            holiday_flag=holiday_flag,
            max_day_idx=day_idx,
        )

    t_end = day_idx + 1
    cal_adj = seasonal_ctx.cal_adj[:t_end]
    in_stock = (on_hand[:t_end] > 0).astype(np.float32)
    deseas_sales = np.where(
        in_stock > 0,
        units_sold[:t_end].astype(np.float32) / np.maximum(cal_adj, 1e-4),
        0.0,
    )

    streaks = compute_zero_streaks(units_sold, on_hand, day_idx=day_idx)

    # Prefix sums allow O(1) pre-streak 56-day window lookups per (store, sku)
    n_stores, n_skus = streaks.shape
    csum_sales = np.concatenate(
        [np.zeros((1, n_stores, n_skus), dtype=np.float64), np.cumsum(deseas_sales, axis=0, dtype=np.float64)],
        axis=0,
    )
    csum_days = np.concatenate(
        [np.zeros((1, n_stores, n_skus), dtype=np.float64), np.cumsum(in_stock, axis=0, dtype=np.float64)],
        axis=0,
    )
    csum_cal = np.concatenate(
        [np.zeros((1, n_stores, n_skus), dtype=np.float64), np.cumsum(cal_adj, axis=0, dtype=np.float64)],
        axis=0,
    )

    # Anchor end just before the zero streak started (keep at least 14 days if streak is huge)
    anchor_end = np.maximum(14, t_end - streaks)
    anchor_start = np.maximum(0, anchor_end - window_days)

    end_sales = np.take_along_axis(csum_sales, anchor_end[None, :, :], axis=0)[0]
    start_sales = np.take_along_axis(csum_sales, anchor_start[None, :, :], axis=0)[0]
    end_days = np.take_along_axis(csum_days, anchor_end[None, :, :], axis=0)[0]
    start_days = np.take_along_axis(csum_days, anchor_start[None, :, :], axis=0)[0]

    valid_days = np.maximum(1.0, end_days - start_days)
    base_deseas_rate = (end_sales - start_sales) / valid_days

    # Expected daily rate on `day_idx` (season/weekday/promo/holiday adjusted)
    expected_daily_rate = base_deseas_rate * cal_adj[day_idx]

    # Sum of daily expected rates across the exact zero-streak days [t_end - streak, t_end)
    streak_start = np.maximum(0, t_end - streaks)
    cal_end = csum_cal[t_end]
    cal_start = np.take_along_axis(csum_cal, streak_start[None, :, :], axis=0)[0]
    expected_sales_over_streak = np.where(
        streaks > 0,
        base_deseas_rate * (cal_end - cal_start),
        0.0,
    )

    # Expected rate tensor over trailing window for peer corroboration
    expected_rate_tensor = base_deseas_rate[None, :, :] * cal_adj

    s_grid, i_grid = np.meshgrid(np.arange(n_stores), np.arange(n_skus), indexing="ij")
    date_str = dates[day_idx].strftime("%Y-%m-%d")

    df = pd.DataFrame(
        {
            "date": date_str,
            "store_id": store_ids[s_grid.ravel()],
            "sku_id": sku_ids[i_grid.ravel()],
            "on_hand": on_hand[day_idx].ravel().astype(np.int32),
            "units_sold": units_sold[day_idx].ravel().astype(np.int32),
            "zero_streak_days": streaks.ravel(),
            "base_deseas_rate": np.round(base_deseas_rate.ravel(), 4),
            "expected_daily_rate": np.round(expected_daily_rate.ravel(), 4),
            "expected_sales_over_streak": np.round(expected_sales_over_streak.ravel(), 4),
            "promo_flag": promo_flag[day_idx].ravel().astype(np.int8),
            "holiday_flag": np.full(n_stores * n_skus, int(holiday_flag[day_idx]), dtype=np.int8),
        }
    )
    return df, expected_rate_tensor
