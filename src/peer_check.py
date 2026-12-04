"""Cross-store and cross-SKU peer corroboration for Zero Days (RT-01).

Before sending a store manager to physically inspect a shelf, every flagged
zero-streak candidate is corroborated against two independent benchmarks:
  (a) Same SKU in peer stores (same `cluster_id`): Are comparable stores still
      selling this product normally? If flat everywhere, it is likely `delisted`.
  (b) Sibling SKUs in the same category & same store: Are other products in the
      same aisle also flat? If the entire category dropped, it is a `demand_dip`.

Root cause output tag: `phantom | demand_dip | delisted | uncertain`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DELISTED_PEER_RATIO,
    DEMAND_DIP_SIBLING_RATIO,
    PEER_WINDOW_MAX_DAYS,
    PEER_WINDOW_MIN_DAYS,
    PHANTOM_PEER_RATIO,
    PHANTOM_SIBLING_RATIO,
)


def classify_root_cause(
    peer_store_ratio: float,
    sibling_sku_ratio: float,
    active_peer_stores: int,
    active_siblings: int,
) -> str:
    """Classify a flagged zero-streak candidate into a diagnostic root cause.

    Parameters
    ----------
    peer_store_ratio : float
        Actual / expected sales of the same SKU across active peer stores.
    sibling_sku_ratio : float
        Actual / expected sales of sibling SKUs (same category, same store).
    active_peer_stores : int
        Number of peer stores with positive stock and meaningful expected demand.
    active_siblings : int
        Number of sibling SKUs in the same category/store with positive stock.
    """
    if active_siblings >= 3 and sibling_sku_ratio < DEMAND_DIP_SIBLING_RATIO:
        return "demand_dip"
    if active_peer_stores >= 2 and peer_store_ratio < DELISTED_PEER_RATIO:
        return "delisted"
    if (
        active_peer_stores >= 2
        and peer_store_ratio >= PHANTOM_PEER_RATIO
        and (active_siblings < 3 or sibling_sku_ratio >= PHANTOM_SIBLING_RATIO)
    ):
        return "phantom"
    return "uncertain"


def run_peer_check(
    flagged_df: pd.DataFrame,
    units_sold: np.ndarray,
    on_hand: np.ndarray,
    expected_rate_tensor: np.ndarray,
    stores_df: pd.DataFrame,
    skus_df: pd.DataFrame,
    store_ids: np.ndarray,
    sku_ids: np.ndarray,
    day_idx: int,
) -> pd.DataFrame:
    """Corroborate flagged zero-streak candidates against cluster peers & siblings."""
    if flagged_df.empty:
        out = flagged_df.copy()
        out["peer_store_ratio"] = np.nan
        out["sibling_sku_ratio"] = np.nan
        out["active_peer_stores"] = 0
        out["active_siblings"] = 0
        out["root_cause"] = pd.Series(dtype=str)
        return out

    store_to_idx = {sid: idx for idx, sid in enumerate(store_ids)}
    sku_to_idx = {kid: idx for idx, kid in enumerate(sku_ids)}

    store_clusters = (
        stores_df.set_index("store_id").loc[store_ids, "cluster_id"].to_numpy(dtype=np.int32)
    )
    sku_cats = skus_df.set_index("sku_id").loc[sku_ids, "category"].to_numpy()

    # Pre-index category -> array of sku indices, cluster -> array of store indices
    cat_to_skus: dict[str, np.ndarray] = {}
    for cat in np.unique(sku_cats):
        cat_to_skus[str(cat)] = np.where(sku_cats == cat)[0]

    cluster_to_stores: dict[int, np.ndarray] = {}
    for cid in np.unique(store_clusters):
        cluster_to_stores[int(cid)] = np.where(store_clusters == cid)[0]

    all_store_indices = np.arange(len(store_ids))

    # Precompute prefix sums over trailing max window for instant window slicing
    max_w = PEER_WINDOW_MAX_DAYS
    t_hist_start = max(0, day_idx - max_w + 1)
    in_stock_w = on_hand[t_hist_start : day_idx + 1] > 0
    w_sales = np.where(in_stock_w, units_sold[t_hist_start : day_idx + 1].astype(np.float64), 0.0)
    w_exp = np.where(in_stock_w, expected_rate_tensor[t_hist_start : day_idx + 1].astype(np.float64), 0.0)
    w_oh_days = in_stock_w.astype(np.int32)

    # Prefix sums along time axis inside the max_w slice
    n_w = w_sales.shape[0]
    p_sales = np.concatenate([np.zeros((1,) + w_sales.shape[1:]), np.cumsum(w_sales, axis=0)], axis=0)
    p_exp = np.concatenate([np.zeros((1,) + w_exp.shape[1:]), np.cumsum(w_exp, axis=0)], axis=0)
    p_days = np.concatenate([np.zeros((1,) + w_oh_days.shape[1:], dtype=np.int32), np.cumsum(w_oh_days, axis=0)], axis=0)

    # Cache aggregated slices by window length so we only slice once per distinct w_len
    slice_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    peer_ratios = np.ones(len(flagged_df), dtype=np.float64)
    sibling_ratios = np.ones(len(flagged_df), dtype=np.float64)
    active_peers_arr = np.zeros(len(flagged_df), dtype=np.int32)
    active_sibs_arr = np.zeros(len(flagged_df), dtype=np.int32)
    root_causes: list[str] = []

    for row_pos, row in enumerate(flagged_df.itertuples(index=False)):
        s_idx = store_to_idx[row.store_id]
        i_idx = sku_to_idx[row.sku_id]
        w_len = int(np.clip(row.zero_streak_days, PEER_WINDOW_MIN_DAYS, PEER_WINDOW_MAX_DAYS))
        w_len = min(w_len, n_w)

        if w_len not in slice_cache:
            t0 = n_w - w_len
            slice_cache[w_len] = (
                p_sales[n_w] - p_sales[t0],
                p_exp[n_w] - p_exp[t0],
                p_days[n_w] - p_days[t0],
            )
        win_sales, win_exp, win_days = slice_cache[w_len]

        # (a) Same SKU in peer stores (same cluster first; fallback to all other stores)
        cid = int(store_clusters[s_idx])
        cluster_peers = cluster_to_stores[cid]
        cluster_peers = cluster_peers[cluster_peers != s_idx]

        peer_mask = (win_days[cluster_peers, i_idx] >= 3) & (win_exp[cluster_peers, i_idx] >= 0.4)
        chosen_peers = cluster_peers[peer_mask]
        if len(chosen_peers) < 2:
            other_stores = all_store_indices[all_store_indices != s_idx]
            other_mask = (win_days[other_stores, i_idx] >= 3) & (win_exp[other_stores, i_idx] >= 0.4)
            chosen_peers = other_stores[other_mask]

        n_peers = int(len(chosen_peers))
        if n_peers > 0:
            tot_peer_exp = float(win_exp[chosen_peers, i_idx].sum())
            tot_peer_act = float(win_sales[chosen_peers, i_idx].sum())
            peer_ratio = tot_peer_act / max(tot_peer_exp, 1e-6)
        else:
            peer_ratio = 1.0

        # (b) Sibling SKUs in the same category and same store
        cat = str(sku_cats[i_idx])
        cat_skus = cat_to_skus[cat]
        sib_skus = cat_skus[cat_skus != i_idx]
        sib_mask = (win_days[s_idx, sib_skus] >= 3) & (win_exp[s_idx, sib_skus] >= 0.4)
        chosen_sibs = sib_skus[sib_mask]

        n_sibs = int(len(chosen_sibs))
        if n_sibs > 0:
            tot_sib_exp = float(win_exp[s_idx, chosen_sibs].sum())
            tot_sib_act = float(win_sales[s_idx, chosen_sibs].sum())
            sib_ratio = tot_sib_act / max(tot_sib_exp, 1e-6)
        else:
            sib_ratio = 1.0

        peer_ratios[row_pos] = round(peer_ratio, 4)
        sibling_ratios[row_pos] = round(sib_ratio, 4)
        active_peers_arr[row_pos] = n_peers
        active_sibs_arr[row_pos] = n_sibs
        root_causes.append(
            classify_root_cause(
                peer_store_ratio=peer_ratio,
                sibling_sku_ratio=sib_ratio,
                active_peer_stores=n_peers,
                active_siblings=n_sibs,
            )
        )

    out = flagged_df.copy()
    out["peer_store_ratio"] = peer_ratios
    out["sibling_sku_ratio"] = sibling_ratios
    out["active_peer_stores"] = active_peers_arr
    out["active_siblings"] = active_sibs_arr
    out["root_cause"] = root_causes
    return out
