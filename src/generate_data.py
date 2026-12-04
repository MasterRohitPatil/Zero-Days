"""Synthetic 18-month retail dataset generator for Zero Days (RT-01).

Generates daily sales and system on-hand inventory across 25 stores, 800 SKUs,
and 548 days (~18 months) with:
  - Weekday seasonality, annual seasonality, holiday spikes, and promo lifts
  - Category-level correlated demand shocks (required for peer corroboration)
  - Store clusters (size, format, city_tier, cluster_id)
  - ~3% phantom stock-out events (positive system stock, ~0 true sales)
  - ~1% delisted SKUs (flat across ALL stores — peer check must downgrade)
  - ~1% category demand dips (category-wide slump — peer check must downgrade)

Air-gap guarantee:
  Ground-truth labels are written ONLY to `data/ground_truth_phantom.csv` and
  are NEVER stored in SQLite or `daily_panel.npz`. Only `src/evaluate.py`
  reads the ground-truth file.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DATA_DIR,
    DB_PATH,
    EVAL_HORIZON_DAYS,
    GROUND_TRUTH_PATH,
    N_CLUSTERS,
    N_DAYS,
    N_SKUS,
    N_STORES,
    PANEL_PATH,
    RANDOM_SEED,
    RECENT_DB_DAYS,
    SAMPLE_DIR,
    START_DATE,
)

CATEGORIES: tuple[str, ...] = (
    "Dairy & Eggs",
    "Staples & Grains",
    "Snacks & Namkeen",
    "Beverages",
    "Personal Care",
    "Home Care",
    "Packaged Foods",
    "Bakery",
    "Baby Care",
    "Frozen & Chilled",
    "Tea & Coffee",
    "Condiments & Spices",
)

SKU_PREFIXES: dict[str, tuple[str, ...]] = {
    "Dairy & Eggs": ("Amul", "Mother Dairy", "Nandini", "Gowardhan", "Epigamia"),
    "Staples & Grains": ("Aashirvaad", "Fortune", "Daawat", "Tata Sampann", "India Gate"),
    "Snacks & Namkeen": ("Haldiram's", "Lay's", "Kurkure", "Bikano", "Balaji"),
    "Beverages": ("Real", "Tropicana", "Paper Boat", "Coca-Cola", "Bisleri"),
    "Personal Care": ("Dove", "Nivea", "Himalaya", "Biotique", "Colgate"),
    "Home Care": ("Surf Excel", "Ariel", "Vim", "Harpic", "Lizol"),
    "Packaged Foods": ("Maggi", "Britannia", "Sunfeast", "Kissan", "MTR"),
    "Bakery": ("Harvest Gold", "Modern", "English Oven", "Wibs", "Bonn"),
    "Baby Care": ("Pampers", "Huggies", "Johnson's", "Cerelac", "Sebamed"),
    "Frozen & Chilled": ("McCain", "Godrej Yummiez", "ITC Master Chef", "Prasuma", "Sumeru"),
    "Tea & Coffee": ("Tata Tea", "Red Label", "Nescafe", "Bru", "Taj Mahal"),
    "Condiments & Spices": ("MDH", "Everest", "Catch", "Veeba", "Ching's"),
}

SKU_ITEMS: dict[str, tuple[str, ...]] = {
    "Dairy & Eggs": ("Full Cream Milk 1L", "Paneer 200g", "Classic Curd 400g", "Salted Butter 100g", "Brown Eggs 6pc"),
    "Staples & Grains": ("Whole Wheat Atta 5kg", "Basmati Rice 1kg", "Toor Dal 1kg", "Sunflower Oil 1L", "Poha 500g"),
    "Snacks & Namkeen": ("Aloo Bhujia 200g", "Classic Salted Chips", "Masala Munch 90g", "Moong Dal 200g", "Khatta Meetha 400g"),
    "Beverages": ("Mixed Fruit Juice 1L", "Mango Drink 600ml", "Aamras 250ml", "Sparkling Cola 750ml", "Mineral Water 1L"),
    "Personal Care": ("Cream Bath Bar 100g", "Soft Moisturiser 200ml", "Neem Face Wash 150ml", "Herbal Shampoo 340ml", "Strong Teeth Paste 200g"),
    "Home Care": ("Matic Liquid 1L", "Front Load Powder 2kg", "Dishwash Gel 500ml", "Toilet Cleaner 1L", "Floor Disinfectant 975ml"),
    "Packaged Foods": ("2-Min Noodles 280g", "Marie Gold 250g", "Dark Fantasy 300g", "Mixed Fruit Jam 500g", "Ready Poha Mix 160g"),
    "Bakery": ("Whole Wheat Bread 400g", "Milk Bread 400g", "Pav Buns 6pc", "Multigrain Loaf 450g", "Rusk Toast 300g"),
    "Baby Care": ("Active Baby Pants M", "Wonder Pants L", "Baby Lotion 200ml", "Wheat Apple Cereal 300g", "Baby Wash 200ml"),
    "Frozen & Chilled": ("French Fries 420g", "Chicken Nuggets 300g", "Veg Burger Patty 360g", "Momos Classic 24pc", "Green Peas 500g"),
    "Tea & Coffee": ("Gold Leaf Tea 500g", "Natural Care Tea 250g", "Classic Instant Coffee 100g", "Roast Coffee 200g", "Rich Blend Tea 500g"),
    "Condiments & Spices": ("Garam Masala 100g", "Turmeric Powder 200g", "Black Salt 100g", "Schezwan Chutney 250g", "Tomato Ketchup 950g"),
}

CITY_TIERS: tuple[str, ...] = ("Tier-1", "Tier-2", "Tier-3")
STORE_AREAS: tuple[str, ...] = (
    "Andheri West", "Bandra", "Powai", "Thane", "Vashi",
    "Indiranagar", "Koramangala", "Whitefield", "Jayanagar", "HSR Layout",
    "Kothrud", "Baner", "Viman Nagar", "Aundh", "Wakad",
    "Gachibowli", "Banjara Hills", "Jubilee Hills", "Madhapur", "Secunderabad",
    "Salt Lake", "Alipore", "Gomti Nagar", "Vaishali Nagar", "Civil Lines",
)


def build_store_master(rng: np.random.Generator) -> pd.DataFrame:
    """Create 25 stores grouped into 5 operational clusters."""
    cluster_profiles = [
        ("Large", "Hypermarket", "Tier-1", 1.35),
        ("Medium", "Supermarket", "Tier-1", 1.10),
        ("Medium", "Supermarket", "Tier-2", 0.95),
        ("Small", "Express", "Tier-1", 0.85),
        ("Small", "Express", "Tier-3", 0.72),
    ]
    rows = []
    for s_idx in range(N_STORES):
        cluster_id = s_idx // (N_STORES // N_CLUSTERS)
        size, fmt, tier, base_scale = cluster_profiles[cluster_id]
        jitter = float(rng.uniform(0.92, 1.08))
        rows.append(
            {
                "store_id": f"STR-{s_idx + 1:02d}",
                "store_name": f"FreshMart {STORE_AREAS[s_idx]}",
                "size": size,
                "format": fmt,
                "city_tier": tier,
                "cluster_id": cluster_id,
                "store_scale": round(base_scale * jitter, 4),
            }
        )
    return pd.DataFrame(rows)


def build_sku_master(rng: np.random.Generator) -> pd.DataFrame:
    """Create 800 SKUs across 12 categories with realistic velocity tiers."""
    # 30% fast (1.8-6.5/day), 45% medium (0.45-1.6/day), 25% slow (0.06-0.30/day)
    # Slow movers naturally produce multi-day zero-sales streaks so we can test
    # adaptive Poisson thresholding vs a naive fixed-day rule.
    tier_choices = rng.choice(
        ["fast", "medium", "slow"],
        size=N_SKUS,
        p=[0.30, 0.45, 0.25],
    )
    rows = []
    for i in range(N_SKUS):
        category = CATEGORIES[i % len(CATEGORIES)]
        brands = SKU_PREFIXES[category]
        items = SKU_ITEMS[category]
        brand = brands[(i // len(CATEGORIES)) % len(brands)]
        item = items[(i // (len(CATEGORIES) * len(brands))) % len(items)]
        variant = (i // (len(CATEGORIES) * len(brands) * len(items))) + 1
        sku_name = f"{brand} {item}" if variant == 1 else f"{brand} {item} (Pack {variant})"

        tier = str(tier_choices[i])
        if tier == "fast":
            base_rate = float(rng.uniform(1.8, 6.2))
            unit_price = float(np.round(rng.uniform(35, 320), 0))
            margin_pct = float(np.round(rng.uniform(0.16, 0.28), 3))
        elif tier == "medium":
            base_rate = float(rng.uniform(0.45, 1.65))
            unit_price = float(np.round(rng.uniform(60, 580), 0))
            margin_pct = float(np.round(rng.uniform(0.18, 0.32), 3))
        else:
            base_rate = float(rng.uniform(0.06, 0.28))
            unit_price = float(np.round(rng.uniform(180, 1200), 0))
            margin_pct = float(np.round(rng.uniform(0.22, 0.36), 3))

        rows.append(
            {
                "sku_id": f"SKU-{i + 1:04d}",
                "sku_name": sku_name,
                "category": category,
                "unit_price": unit_price,
                "margin_pct": margin_pct,
                "velocity_tier": tier,
                "base_rate": round(base_rate, 4),
            }
        )
    return pd.DataFrame(rows)


def build_holidays_and_promos(
    dates: pd.DatetimeIndex,
    stores_df: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate retail holidays with demand spikes and store-category promos."""
    holiday_specs = [
        ("2025-01-26", "Republic Day", 1.45),
        ("2025-03-14", "Holi", 1.75),
        ("2025-04-14", "Spring Harvest", 1.40),
        ("2025-08-15", "Independence Day", 1.50),
        ("2025-08-27", "Ganesh Chaturthi", 1.60),
        ("2025-10-02", "Gandhi Jayanti / Navratri", 1.55),
        ("2025-10-20", "Diwali Peak", 1.90),
        ("2025-12-25", "Christmas", 1.65),
        ("2026-01-01", "New Year", 1.70),
        ("2026-01-26", "Republic Day", 1.45),
        ("2026-03-04", "Holi", 1.75),
        ("2026-06-21", "Mid-Year Mega Sale", 1.55),
    ]
    holiday_rows = []
    date_set = set(dates.strftime("%Y-%m-%d"))
    for h_date, name, lift in holiday_specs:
        if h_date in date_set:
            holiday_rows.append(
                {"date": h_date, "holiday_name": name, "lift_multiplier": lift}
            )
    holidays_df = pd.DataFrame(holiday_rows)

    promo_rows = []
    store_ids = stores_df["store_id"].tolist()
    for p_idx in range(85):
        start_offset = int(rng.integers(5, N_DAYS - 10))
        duration = int(rng.integers(4, 9))
        s_date = dates[start_offset].strftime("%Y-%m-%d")
        e_date = dates[min(N_DAYS - 1, start_offset + duration - 1)].strftime("%Y-%m-%d")
        promo_rows.append(
            {
                "promo_id": f"PRM-{p_idx + 1:03d}",
                "store_id": store_ids[int(rng.integers(0, N_STORES))],
                "category": CATEGORIES[int(rng.integers(0, len(CATEGORIES)))],
                "start_date": s_date,
                "end_date": e_date,
                "lift_multiplier": round(float(rng.uniform(1.35, 1.75)), 2),
            }
        )
    promos_df = pd.DataFrame(promo_rows)
    return holidays_df, promos_df


def generate_dataset(seed: int = RANDOM_SEED) -> dict[str, int | float | str]:
    """Generate the full 18-month retail simulation and persist artifacts."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=START_DATE, periods=N_DAYS, freq="D")
    date_strs = dates.strftime("%Y-%m-%d").to_numpy(dtype=str)

    stores_df = build_store_master(rng)
    skus_df = build_sku_master(rng)
    holidays_df, promos_df = build_holidays_and_promos(dates, stores_df, rng)

    cat_to_idx = {cat: idx for idx, cat in enumerate(CATEGORIES)}
    sku_cat_idx = skus_df["category"].map(cat_to_idx).to_numpy(dtype=np.int32)
    store_to_idx = {sid: idx for idx, sid in enumerate(stores_df["store_id"])}
    date_to_idx = {d: idx for idx, d in enumerate(date_strs)}

    # 1. Expected demand tensor: shape (N_DAYS, N_STORES, N_SKUS)
    weekday_weights = np.array([0.86, 0.88, 0.91, 0.94, 1.12, 1.32, 1.27], dtype=np.float32)
    dow_factor = weekday_weights[dates.dayofweek.to_numpy()]

    day_of_year = dates.dayofyear.to_numpy(dtype=np.float32)
    annual_season = (
        1.0 + 0.12 * np.sin(2.0 * np.pi * (day_of_year - 250.0) / 365.0)
    ).astype(np.float32)

    holiday_mult = np.ones(N_DAYS, dtype=np.float32)
    holiday_flag = np.zeros(N_DAYS, dtype=np.int8)
    for row in holidays_df.itertuples(index=False):
        t_idx = date_to_idx[row.date]
        holiday_mult[t_idx] = float(row.lift_multiplier)
        holiday_flag[t_idx] = 1

    # Promo lift tensor at (day, store, category) granularity
    n_cats = len(CATEGORIES)
    cat_promo_mult = np.ones((N_DAYS, N_STORES, n_cats), dtype=np.float32)
    cat_promo_flag = np.zeros((N_DAYS, N_STORES, n_cats), dtype=np.int8)
    for row in promos_df.itertuples(index=False):
        t0 = date_to_idx[row.start_date]
        t1 = date_to_idx[row.end_date] + 1
        s_idx = store_to_idx[row.store_id]
        c_idx = cat_to_idx[row.category]
        cat_promo_mult[t0:t1, s_idx, c_idx] = np.maximum(
            cat_promo_mult[t0:t1, s_idx, c_idx], float(row.lift_multiplier)
        )
        cat_promo_flag[t0:t1, s_idx, c_idx] = 1

    # Correlated category-store-day shocks (essential for sibling SKU corroboration)
    cat_daily_shock = np.exp(
        rng.normal(loc=-0.02, scale=0.18, size=(N_DAYS, N_STORES, n_cats))
    ).astype(np.float32)
    cat_daily_shock = np.clip(cat_daily_shock, 0.55, 1.65)

    # 2. Inject ~1% Category Demand Dips into category shock BEFORE drawing Poisson sales
    # Include historical dips plus 2 dips in the final 30-day eval window (1 active on final day)
    demand_dip_mask = np.zeros((N_DAYS, N_STORES, N_SKUS), dtype=bool)
    dip_specs = [
        (95, 110, 2, list(range(N_STORES))),      # historical chain-wide dip
        (230, 244, 5, list(range(N_STORES))),     # historical chain-wide dip
        (360, 375, 8, list(range(N_STORES))),     # historical chain-wide dip
        (N_DAYS - 28, N_DAYS - 15, 3, list(range(N_STORES))),  # eval window: Beverages dip
        (N_DAYS - 12, N_DAYS, 6, list(range(N_STORES))),       # active final day: Packaged Foods dip
    ]
    for t0, t1, cat_id, affected_stores in dip_specs:
        cat_daily_shock[t0:t1, affected_stores, cat_id] *= 0.05
        sku_in_cat_idx = np.where(sku_cat_idx == cat_id)[0]
        demand_dip_mask[np.ix_(np.arange(t0, t1), affected_stores, sku_in_cat_idx)] = True

    # Assemble expected rate lambda[t, s, i]
    day_factor = (dow_factor * annual_season * holiday_mult)[:, None, None]
    store_scale = stores_df["store_scale"].to_numpy(dtype=np.float32)[None, :, None]
    sku_base = skus_df["base_rate"].to_numpy(dtype=np.float32)[None, None, :]

    # Map (day, store, category) shocks & promos to (day, store, sku)
    cat_combined = cat_daily_shock * cat_promo_mult
    expected_rate = day_factor * store_scale * sku_base * cat_combined[:, :, sku_cat_idx]
    promo_flag_3d = cat_promo_flag[:, :, sku_cat_idx]

    # Sample baseline demand
    sales = rng.poisson(expected_rate).astype(np.int16)

    # 3. Inject ~1% Delisted SKU events (8 SKUs flat across ALL 25 stores)
    delisted_mask = np.zeros((N_DAYS, N_STORES, N_SKUS), dtype=bool)
    # Pick 8 SKUs that are NOT in active demand_dip categories on the final day,
    # preferring medium/fast movers so peer_check proves it catches realistic false positives
    candidate_delist = np.where(
        (skus_df["velocity_tier"].isin(["fast", "medium"]).to_numpy())
        & (~np.isin(sku_cat_idx, [3, 6]))
    )[0]
    delisted_skus = rng.choice(candidate_delist, size=8, replace=False)
    delisted_start_by_sku: dict[int, int] = {}
    for idx_pos, sku_i in enumerate(delisted_skus):
        # Mix historical & active eval-window delistings
        t_start = int(N_DAYS - rng.integers(12, 38)) if idx_pos < 6 else int(rng.integers(150, 420))
        delisted_start_by_sku[int(sku_i)] = t_start
        delisted_mask[t_start:, :, sku_i] = True
        sales[t_start:, :, sku_i] = 0

    # 4. Inject ~3% Phantom Stock-Out events (~600 store-SKU pairs out of 20,000)
    phantom_mask = np.zeros((N_DAYS, N_STORES, N_SKUS), dtype=bool)
    all_pairs = [(s, i) for s in range(N_STORES) for i in range(N_SKUS)]
    # Exclude delisted SKUs from phantom assignment to keep ground truth unambiguous
    eligible_pairs = np.array(
        [(s, i) for s, i in all_pairs if i not in delisted_start_by_sku],
        dtype=np.int32,
    )
    n_phantom_pairs = int(round(0.03 * N_STORES * N_SKUS))  # 600 pairs
    chosen_indices = rng.choice(len(eligible_pairs), size=n_phantom_pairs, replace=False)
    phantom_pairs = eligible_pairs[chosen_indices]

    phantom_events: list[tuple[int, int, int, int, int]] = []
    # Split: 150 historical, 150 active during eval window, 300 active on final day (~12/store)
    for k, (s_idx, i_idx) in enumerate(phantom_pairs):
        if k < 150:
            t0 = int(rng.integers(75, N_DAYS - EVAL_HORIZON_DAYS - 30))
            dur = int(rng.integers(10, 29))
            t1 = min(t0 + dur, N_DAYS - EVAL_HORIZON_DAYS - 1)
        elif k < 300:
            # Occurs within eval window and resolves before final day
            t0 = int(rng.integers(N_DAYS - EVAL_HORIZON_DAYS - 10, N_DAYS - 12))
            dur = int(rng.integers(10, 23))
            t1 = min(t0 + dur, N_DAYS - 2)
        else:
            # Active on the final day (N_DAYS - 1) — drives live morning shelf check!
            dur = int(rng.integers(8, 29))
            t0 = N_DAYS - dur
            t1 = N_DAYS

        # Skip any day overlapping a category demand_dip on the exact same cell
        if np.any(demand_dip_mask[t0:t1, s_idx, i_idx]):
            continue

        mean_r = float(skus_df.loc[i_idx, "base_rate"] * stores_df.loc[s_idx, "store_scale"])
        stuck_qty = int(np.clip(rng.integers(max(4, int(3 * mean_r)), max(12, int(12 * mean_r))), 4, 48))
        phantom_events.append((s_idx, i_idx, t0, t1, stuck_qty))
        phantom_mask[t0:t1, s_idx, i_idx] = True
        sales[t0:t1, s_idx, i_idx] = 0

    # Pre-index phantom starts & ends per day for fast inventory simulation
    phantom_start_at_day: dict[int, list[tuple[int, int, int]]] = {}
    phantom_end_at_day: dict[int, list[tuple[int, int]]] = {}
    for s_idx, i_idx, t0, t1, stuck_qty in phantom_events:
        phantom_start_at_day.setdefault(t0, []).append((s_idx, i_idx, stuck_qty))
        if t1 < N_DAYS:
            phantom_end_at_day.setdefault(t1, []).append((s_idx, i_idx))

    # 5. Simulate true stock vs system on-hand inventory across all 548 days
    pair_mean_rate = (
        stores_df["store_scale"].to_numpy(dtype=np.float32)[:, None]
        * skus_df["base_rate"].to_numpy(dtype=np.float32)[None, :]
    )
    reorder_point = np.maximum(3, np.round(7.0 * pair_mean_rate)).astype(np.int32)
    order_up_to = np.maximum(10, np.round(21.0 * pair_mean_rate)).astype(np.int32)

    true_stock = np.maximum(6, np.round(14.0 * pair_mean_rate)).astype(np.int32)
    sys_stock = true_stock.copy()
    pending_qty = np.zeros((N_STORES, N_SKUS), dtype=np.int32)
    lead_timer = np.zeros((N_STORES, N_SKUS), dtype=np.int16)

    on_hand_arr = np.zeros((N_DAYS, N_STORES, N_SKUS), dtype=np.int16)
    actual_sales = np.zeros((N_DAYS, N_STORES, N_SKUS), dtype=np.int16)

    for t in range(N_DAYS):
        # Receive incoming replenishment orders
        arriving = (lead_timer == 1) & (pending_qty > 0)
        if np.any(arriving):
            true_stock[arriving] += pending_qty[arriving]
            sys_stock[arriving] += pending_qty[arriving]
            pending_qty[arriving] = 0
        lead_timer = np.maximum(0, lead_timer - 1)

        # Apply phantom stock-out loss (shelf becomes empty while system stays positive)
        if t in phantom_start_at_day:
            for s_idx, i_idx, stuck_qty in phantom_start_at_day[t]:
                true_stock[s_idx, i_idx] = 0
                sys_stock[s_idx, i_idx] = stuck_qty
                pending_qty[s_idx, i_idx] = 0
                lead_timer[s_idx, i_idx] = 0

        # Apply audit correction when a historical phantom resolves
        if t in phantom_end_at_day:
            for s_idx, i_idx in phantom_end_at_day[t]:
                sys_stock[s_idx, i_idx] = 0
                true_stock[s_idx, i_idx] = 0

        # Ensure delisted SKUs keep positive on-hand paper stock
        for sku_i, d_start in delisted_start_by_sku.items():
            if t == d_start:
                sys_stock[:, sku_i] = np.maximum(sys_stock[:, sku_i], 8)
                true_stock[:, sku_i] = sys_stock[:, sku_i]

        # Record start-of-day system on-hand inventory
        on_hand_arr[t] = np.clip(sys_stock, 0, 32000).astype(np.int16)

        # Cap normal sales at true physical stock (natural stock-outs leave sales = 0 & sys_stock = 0)
        day_demand = sales[t].astype(np.int32)
        day_sold = np.minimum(day_demand, np.maximum(0, true_stock))
        # Ensure masked phantom / delisted cells stay at 0 sales
        day_sold[phantom_mask[t]] = 0
        day_sold[delisted_mask[t]] = 0

        actual_sales[t] = day_sold.astype(np.int16)
        true_stock -= day_sold
        sys_stock = np.maximum(0, sys_stock - day_sold)

        # Auto-reorder trigger sees ONLY sys_stock (so phantom stock never triggers a reorder!)
        needs_order = (
            (sys_stock <= reorder_point)
            & (pending_qty == 0)
            & (~delisted_mask[t])
        )
        if np.any(needs_order):
            order_qty = np.maximum(1, order_up_to - sys_stock)
            pending_qty[needs_order] = order_qty[needs_order]
            # 1-2 days normal lead time; occasional 3-4 days creates realistic natural stock-outs
            lead_days = rng.choice([1, 2, 3, 4], size=int(np.sum(needs_order)), p=[0.45, 0.40, 0.10, 0.05])
            lead_timer[needs_order] = lead_days.astype(np.int16)

    # 6. Persist compact operational array (NO ground truth inside!)
    np.savez_compressed(
        PANEL_PATH,
        dates=date_strs,
        store_ids=stores_df["store_id"].to_numpy(dtype=str),
        sku_ids=skus_df["sku_id"].to_numpy(dtype=str),
        units_sold=actual_sales,
        on_hand=on_hand_arr,
        promo_flag=promo_flag_3d,
        holiday_flag=holiday_flag,
    )

    # 7. Populate SQLite operational database (last 90 days of daily rows + master tables)
    if DB_PATH.exists():
        DB_PATH.unlink()
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = OFF;")

    stores_df.to_sql("stores", conn, if_exists="replace", index=False)
    skus_df.drop(columns=["base_rate"]).to_sql("skus", conn, if_exists="replace", index=False)
    promos_df.to_sql("promo_calendar", conn, if_exists="replace", index=False)
    holidays_df.to_sql("holidays", conn, if_exists="replace", index=False)

    recent_start = N_DAYS - RECENT_DB_DAYS
    t_grid, s_grid, i_grid = np.meshgrid(
        np.arange(recent_start, N_DAYS),
        np.arange(N_STORES),
        np.arange(N_SKUS),
        indexing="ij",
    )
    recent_df = pd.DataFrame(
        {
            "date": date_strs[t_grid.ravel()],
            "store_id": stores_df["store_id"].to_numpy()[s_grid.ravel()],
            "sku_id": skus_df["sku_id"].to_numpy()[i_grid.ravel()],
            "units_sold": actual_sales[recent_start:].ravel(),
            "on_hand": on_hand_arr[recent_start:].ravel(),
            "promo_flag": promo_flag_3d[recent_start:].ravel(),
            "holiday_flag": holiday_flag[t_grid.ravel()],
        }
    )
    recent_df.to_sql("recent_daily_sales", conn, if_exists="replace", index=False, chunksize=50_000)
    conn.execute(
        "CREATE INDEX idx_recent_store_sku_date ON recent_daily_sales (store_id, sku_id, date);"
    )
    conn.execute(
        "CREATE INDEX idx_recent_store_date ON recent_daily_sales (store_id, date);"
    )
    conn.commit()
    conn.close()

    # 8. Write air-gapped ground-truth label file for evaluate.py ONLY
    eval_start = N_DAYS - EVAL_HORIZON_DAYS
    ev_t, ev_s, ev_i = np.meshgrid(
        np.arange(eval_start, N_DAYS),
        np.arange(N_STORES),
        np.arange(N_SKUS),
        indexing="ij",
    )
    ev_phantom = phantom_mask[eval_start:].ravel()
    ev_delisted = delisted_mask[eval_start:].ravel()
    ev_dip = demand_dip_mask[eval_start:].ravel()

    event_type = np.full(ev_phantom.shape, "normal", dtype=object)
    event_type[ev_dip] = "demand_dip"
    event_type[ev_delisted] = "delisted"
    event_type[ev_phantom] = "phantom"

    gt_df = pd.DataFrame(
        {
            "date": date_strs[ev_t.ravel()],
            "store_id": stores_df["store_id"].to_numpy()[ev_s.ravel()],
            "sku_id": skus_df["sku_id"].to_numpy()[ev_i.ravel()],
            "ground_truth_phantom": ev_phantom.astype(np.int8),
            "event_type": event_type,
        }
    )
    gt_df.to_csv(GROUND_TRUTH_PATH, index=False)

    # 9. Save small tracked schema samples for GitHub repository preview
    stores_df.head(5).to_csv(SAMPLE_DIR / "stores_sample.csv", index=False)
    skus_df.drop(columns=["base_rate"]).head(15).to_csv(SAMPLE_DIR / "skus_sample.csv", index=False)
    promos_df.head(15).to_csv(SAMPLE_DIR / "promo_calendar_sample.csv", index=False)
    sample_sales = recent_df[
        recent_df["store_id"].isin(["STR-01", "STR-02", "STR-03"])
        & recent_df["sku_id"].isin([f"SKU-{k:04d}" for k in range(1, 16)])
        & (recent_df["date"] >= date_strs[N_DAYS - 30])
    ]
    sample_sales.to_csv(SAMPLE_DIR / "sales_inventory_sample.csv", index=False)

    summary = {
        "n_days": N_DAYS,
        "n_stores": N_STORES,
        "n_skus": N_SKUS,
        "total_rows": N_DAYS * N_STORES * N_SKUS,
        "phantom_events_injected": len(phantom_events),
        "delisted_skus_injected": len(delisted_skus),
        "eval_phantom_rows": int(ev_phantom.sum()),
        "eval_delisted_rows": int(ev_delisted.sum()),
        "eval_demand_dip_rows": int(ev_dip.sum()),
        "latest_date": str(date_strs[-1]),
    }
    return summary


if __name__ == "__main__":
    stats = generate_dataset()
    print("=== Zero Days Synthetic Dataset Generated ===")
    for key, val in stats.items():
        print(f"  {key}: {val:,}" if isinstance(val, int) else f"  {key}: {val}")
