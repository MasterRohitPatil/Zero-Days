"""Value ranker and strict 20-shelf/day/store budget constraint for Zero Days.

Ranks corroborated phantom candidates by expected financial value at risk:
    priority_score = effective_phantom_prob * (units_on_hand * unit_price)

where `effective_phantom_prob = phantom_prob * root_cause_weight`, so confirmed
phantoms (weight=1.0) fill the morning checklist while uncertain, demand_dip,
and delisted rows (weight=0.0) are suppressed from consuming the 20-check budget.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DAILY_CHECK_BUDGET  # noqa: E402

ROOT_CAUSE_WEIGHTS: dict[str, float] = {
    "phantom": 1.0,
    "uncertain": 0.0,
    "demand_dip": 0.0,
    "delisted": 0.0,
}


def build_plain_english_reason(
    expected_daily_rate: float,
    zero_streak_days: int,
    on_hand: int,
    root_cause: str,
    peer_store_ratio: float | None = None,
    sibling_sku_ratio: float | None = None,
) -> str:
    """Create a concise, manager-friendly shelf-check explanation."""
    rate_str = f"~{expected_daily_rate:.1f}/day" if expected_daily_rate >= 0.5 else f"~{expected_daily_rate:.2f}/day"
    base = (
        f"Sells {rate_str}, none for {int(zero_streak_days)} days, "
        f"system shows {int(on_hand)} units"
    )
    if root_cause == "phantom":
        if peer_store_ratio is not None and not np.isnan(peer_store_ratio):
            return f"{base} (peer stores at {peer_store_ratio:.0%})"
        return f"{base} (peer stores selling normally)"
    if root_cause == "demand_dip":
        if sibling_sku_ratio is not None and not np.isnan(sibling_sku_ratio):
            return f"{base} — category siblings at {sibling_sku_ratio:.0%} (demand dip)"
        return f"{base} — category-wide slump (demand dip)"
    if root_cause == "delisted":
        if peer_store_ratio is not None and not np.isnan(peer_store_ratio):
            return f"{base} — peer stores also at {peer_store_ratio:.0%} (likely delisted)"
        return f"{base} — flat across cluster stores (likely delisted)"
    return f"{base} (needs quick check; peer signal mixed)"


def score_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """Attach rupees_at_risk, effective_phantom_prob, priority_score, and reason."""
    if df.empty:
        out = df.copy()
        for col in ("rupees_at_risk", "effective_phantom_prob", "priority_score", "reason"):
            out[col] = pd.Series(dtype=float if col != "reason" else str)
        return out

    out = df.copy()
    if "root_cause" not in out.columns:
        out["root_cause"] = "phantom"

    weights = out["root_cause"].map(ROOT_CAUSE_WEIGHTS).fillna(0.0).to_numpy(dtype=np.float64)
    phantom_prob = out["phantom_prob"].to_numpy(dtype=np.float64)
    on_hand = out["on_hand"].to_numpy(dtype=np.int64)
    unit_price = out["unit_price"].to_numpy(dtype=np.float64)

    rupees_at_risk = np.maximum(0.0, on_hand * unit_price)
    effective_prob = phantom_prob * weights
    priority_score = effective_prob * rupees_at_risk

    out["rupees_at_risk"] = np.round(rupees_at_risk, 2)
    out["effective_phantom_prob"] = np.round(effective_prob, 4)
    out["priority_score"] = np.round(priority_score, 2)

    peer_col = out["peer_store_ratio"] if "peer_store_ratio" in out.columns else [None] * len(out)
    sib_col = out["sibling_sku_ratio"] if "sibling_sku_ratio" in out.columns else [None] * len(out)
    reasons = [
        build_plain_english_reason(
            expected_daily_rate=float(r),
            zero_streak_days=int(z),
            on_hand=int(oh),
            root_cause=str(rc),
            peer_store_ratio=pr,
            sibling_sku_ratio=sr,
        )
        for r, z, oh, rc, pr, sr in zip(
            out["expected_daily_rate"],
            out["zero_streak_days"],
            out["on_hand"],
            out["root_cause"],
            peer_col,
            sib_col,
        )
    ]
    out["reason"] = reasons
    return out


def rank_daily_alerts(
    candidates_df: pd.DataFrame,
    daily_budget: int = DAILY_CHECK_BUDGET,
    include_suppressed: bool = False,
) -> pd.DataFrame:
    """Rank candidates by value-at-risk and enforce top-K budget per store-day.

    Parameters
    ----------
    candidates_df : pd.DataFrame
        Flagged candidates with `date`, `store_id`, `sku_id`, `on_hand`,
        `unit_price`, `phantom_prob`, and `root_cause`.
    daily_budget : int
        Hard cap on physical shelf checks per store per day (default: 20).
    include_suppressed : bool
        If True, returns both Top-20 actionable checks (`in_top_20=True`) and
        suppressed/overflow items (`in_top_20=False`) for diagnostic views.
    """
    if daily_budget <= 0:
        raise ValueError("daily_budget must be a positive integer.")

    scored = score_candidates(candidates_df)
    if scored.empty:
        scored["rank"] = pd.Series(dtype=int)
        scored["in_top_20"] = pd.Series(dtype=bool)
        return scored

    actionable = scored[scored["priority_score"] > 0].copy()
    suppressed = scored[scored["priority_score"] <= 0].copy()

    # Sort deterministically within each (date, store_id) and enforce budget cap
    actionable = actionable.sort_values(
        by=["date", "store_id", "priority_score", "rupees_at_risk", "sku_id"],
        ascending=[True, True, False, False, True],
    )
    actionable["store_day_pos"] = actionable.groupby(["date", "store_id"]).cumcount() + 1

    top_k = actionable[actionable["store_day_pos"] <= daily_budget].copy()
    top_k["rank"] = top_k["store_day_pos"].astype(int)
    top_k["in_top_20"] = True
    top_k = top_k.drop(columns=["store_day_pos"])

    if not include_suppressed:
        return top_k.reset_index(drop=True)

    overflow = actionable[actionable["store_day_pos"] > daily_budget].copy()
    overflow["rank"] = 0
    overflow["in_top_20"] = False
    overflow = overflow.drop(columns=["store_day_pos"])

    suppressed["rank"] = 0
    suppressed["in_top_20"] = False

    combined = pd.concat([top_k, overflow, suppressed], ignore_index=True)
    return combined.sort_values(
        by=["date", "store_id", "in_top_20", "priority_score", "rupees_at_risk"],
        ascending=[True, True, False, False, False],
    ).reset_index(drop=True)
