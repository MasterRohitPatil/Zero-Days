"""Evaluation harness for Zero Days (RT-01).

AIR-GAP RULE:
  This is the ONLY module in the repository allowed to load
  `data/ground_truth_phantom.csv`. None of the detection modules (baseline,
  zero_streak_test, peer_check, ranker, rupee_estimator) ever touch it.

Measures across the 30-day evaluation horizon (750 store-days):
  1. Precision@20 (mean across store-days & overall Top-20)
  2. Recall@20 (fraction of ground-truth phantom rows captured inside Top-20)
     and Incident Recall (fraction of distinct true phantom events caught)
  3. Root-cause breakdown (`phantom`, `uncertain`, `demand_dip`, `delisted`)
     showing how peer_check suppresses demand_dip & delisted false positives
  4. 3-way ablation benchmark:
       - Fixed N=7 rule (naive baseline)
       - Adaptive Poisson only (per-SKU N, no peer check)
       - Zero Days Full Pipeline (Adaptive Poisson + Peer Check + Value Ranker)
"""

from __future__ import annotations

import json
import sqlite3
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import compute_baselines_for_day, estimate_seasonal_context  # noqa: E402
from src.config import (  # noqa: E402
    DAILY_CHECK_BUDGET,
    DB_PATH,
    EVAL_HORIZON_DAYS,
    EVAL_RESULTS_PATH,
    GROUND_TRUTH_PATH,
    PANEL_PATH,
)
from src.peer_check import run_peer_check  # noqa: E402
from src.ranker import rank_daily_alerts  # noqa: E402
from src.rupee_estimator import estimate_from_alerts_df, format_rupee_report  # noqa: E402
from src.zero_streak_test import run_zero_streak_test  # noqa: E402


def _score_top20_vs_truth(
    ranked_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    store_days_total: int,
) -> dict[str, float | int]:
    """Compute Precision@20, Recall@20, F1@20, and incident recall."""
    merged = ranked_df.merge(
        gt_df[["date", "store_id", "sku_id", "ground_truth_phantom", "event_type"]],
        on=["date", "store_id", "sku_id"],
        how="left",
    )
    merged["ground_truth_phantom"] = merged["ground_truth_phantom"].fillna(0).astype(int)

    total_alerts = len(merged)
    true_positives = int(merged["ground_truth_phantom"].sum())
    false_positives = total_alerts - true_positives

    overall_precision = true_positives / total_alerts if total_alerts > 0 else 0.0
    per_sd = (
        merged.groupby(["date", "store_id"])["ground_truth_phantom"]
        .mean()
        .to_numpy()
    )
    mean_store_day_p20 = float(np.mean(per_sd)) if len(per_sd) > 0 else 0.0

    total_gt_positives = int(gt_df["ground_truth_phantom"].sum())
    row_recall = true_positives / total_gt_positives if total_gt_positives > 0 else 0.0

    # Unique (store_id, sku_id) phantom incidents caught at least once in Top-20
    gt_pairs = set(
        gt_df.loc[gt_df["ground_truth_phantom"] == 1, ["store_id", "sku_id"]]
        .itertuples(index=False, name=None)
    )
    caught_pairs = set(
        merged.loc[merged["ground_truth_phantom"] == 1, ["store_id", "sku_id"]]
        .itertuples(index=False, name=None)
    )
    incident_recall = len(caught_pairs) / len(gt_pairs) if gt_pairs else 0.0

    f1 = (
        2 * overall_precision * row_recall / (overall_precision + row_recall)
        if (overall_precision + row_recall) > 0
        else 0.0
    )

    return {
        "store_days_evaluated": store_days_total,
        "total_alerts_issued": total_alerts,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "precision_at_20": round(overall_precision, 4),
        "mean_store_day_precision_at_20": round(mean_store_day_p20, 4),
        "recall_at_20": round(row_recall, 4),
        "incident_recall": round(incident_recall, 4),
        "f1_at_20": round(f1, 4),
        "dip_false_positives_in_top20": int((merged["event_type"] == "demand_dip").sum()),
        "delisted_false_positives_in_top20": int((merged["event_type"] == "delisted").sum()),
    }


def run_evaluation(save_to_db: bool = True) -> dict:
    """Run the full 30-day pipeline evaluation and 3-way ablation benchmark."""
    if not PANEL_PATH.exists() or not DB_PATH.exists() or not GROUND_TRUTH_PATH.exists():
        raise FileNotFoundError(
            "Dataset files not found. Run `python src/generate_data.py` first."
        )

    panel = np.load(PANEL_PATH, allow_pickle=False)
    dates = pd.to_datetime(panel["dates"])
    store_ids = panel["store_ids"]
    sku_ids = panel["sku_ids"]
    units_sold = panel["units_sold"]
    on_hand = panel["on_hand"]
    promo_flag = panel["promo_flag"]
    holiday_flag = panel["holiday_flag"]

    conn = sqlite3.connect(DB_PATH)
    stores_df = pd.read_sql_query("SELECT * FROM stores", conn)
    skus_df = pd.read_sql_query("SELECT * FROM skus", conn)
    conn.close()

    gt_df = pd.read_csv(GROUND_TRUTH_PATH)

    n_days = len(dates)
    eval_start = n_days - EVAL_HORIZON_DAYS

    # Estimate calendar multipliers strictly prior to eval window (zero future leakage)
    prior_ctx = estimate_seasonal_context(
        dates=dates,
        units_sold=units_sold,
        on_hand=on_hand,
        promo_flag=promo_flag,
        holiday_flag=holiday_flag,
        max_day_idx=eval_start - 1,
    )
    # Project learned calendar factors across the full timeline
    d_dow = prior_ctx.dow_mult[dates.dayofweek.to_numpy()][:, None, None]
    d_mon = prior_ctx.month_mult[dates.month.to_numpy()][:, None, None]
    d_hol = np.where(holiday_flag[:, None, None] > 0, prior_ctx.holiday_lift, 1.0).astype(np.float32)
    d_prm = np.where(promo_flag > 0, prior_ctx.promo_lift, 1.0).astype(np.float32)
    prior_ctx.cal_adj = (d_dow * d_mon * d_hol * d_prm).astype(np.float32)

    fixed_n7_frames: list[pd.DataFrame] = []
    poisson_only_frames: list[pd.DataFrame] = []
    full_all_frames: list[pd.DataFrame] = []
    full_top20_frames: list[pd.DataFrame] = []

    sku_meta = skus_df[["sku_id", "sku_name", "category", "unit_price", "margin_pct"]]

    for day_idx in range(eval_start, n_days):
        base_df, exp_tensor = compute_baselines_for_day(
            dates=dates,
            units_sold=units_sold,
            on_hand=on_hand,
            promo_flag=promo_flag,
            holiday_flag=holiday_flag,
            store_ids=store_ids,
            sku_ids=sku_ids,
            day_idx=day_idx,
            seasonal_ctx=prior_ctx,
        )
        base_df = base_df.merge(sku_meta, on="sku_id", how="left")

        # Baseline 1: Fixed global N=7 threshold ranked by rupees_at_risk
        fixed_cands = base_df[(base_df["on_hand"] > 0) & (base_df["zero_streak_days"] >= 7)].copy()
        fixed_cands["phantom_prob"] = 1.0
        fixed_cands["root_cause"] = "phantom"
        fixed_n7_frames.append(rank_daily_alerts(fixed_cands, daily_budget=DAILY_CHECK_BUDGET))

        # Step 2: Per-SKU adaptive Poisson zero-streak test
        tested_df = run_zero_streak_test(base_df)
        flagged_df = tested_df[tested_df["is_flagged"]].copy()

        # Baseline 2: Adaptive Poisson only (no peer check)
        p_only = flagged_df.copy()
        p_only["root_cause"] = "phantom"
        poisson_only_frames.append(rank_daily_alerts(p_only, daily_budget=DAILY_CHECK_BUDGET))

        # Step 3: Cross-store & cross-SKU peer corroboration
        corroborated_df = run_peer_check(
            flagged_df=flagged_df,
            units_sold=units_sold,
            on_hand=on_hand,
            expected_rate_tensor=exp_tensor,
            stores_df=stores_df,
            skus_df=skus_df,
            store_ids=store_ids,
            sku_ids=sku_ids,
            day_idx=day_idx,
        )

        # Step 4: Value ranker with 20-check/store/day cap
        ranked_all = rank_daily_alerts(
            corroborated_df,
            daily_budget=DAILY_CHECK_BUDGET,
            include_suppressed=True,
        )
        full_all_frames.append(ranked_all)
        full_top20_frames.append(ranked_all[ranked_all["in_top_20"]].copy())

    fixed_df = pd.concat(fixed_n7_frames, ignore_index=True)
    poisson_df = pd.concat(poisson_only_frames, ignore_index=True)
    full_all_df = pd.concat(full_all_frames, ignore_index=True)
    full_top20_df = pd.concat(full_top20_frames, ignore_index=True)

    store_days_total = EVAL_HORIZON_DAYS * len(store_ids)

    ablation = {
        "fixed_n7": _score_top20_vs_truth(fixed_df, gt_df, store_days_total),
        "adaptive_poisson_only": _score_top20_vs_truth(poisson_df, gt_df, store_days_total),
        "zero_days_full": _score_top20_vs_truth(full_top20_df, gt_df, store_days_total),
    }

    # Root-cause breakdown across ALL flagged candidates & Top-20
    all_with_gt = full_all_df.merge(
        gt_df[["date", "store_id", "sku_id", "ground_truth_phantom", "event_type"]],
        on=["date", "store_id", "sku_id"],
        how="left",
    )
    all_with_gt["ground_truth_phantom"] = all_with_gt["ground_truth_phantom"].fillna(0).astype(int)
    total_gt_phantoms = int(gt_df["ground_truth_phantom"].sum())

    root_cause_breakdown = {}
    for tag in ("phantom", "uncertain", "demand_dip", "delisted"):
        sub = all_with_gt[all_with_gt["root_cause"] == tag]
        sub_top20 = sub[sub["in_top_20"]]
        tp_all = int(sub["ground_truth_phantom"].sum())
        tp_top20 = int(sub_top20["ground_truth_phantom"].sum())
        root_cause_breakdown[tag] = {
            "flagged_candidates": int(len(sub)),
            "in_top_20_count": int(len(sub_top20)),
            "true_phantoms_flagged": tp_all,
            "true_phantoms_in_top_20": tp_top20,
            "precision_within_tag": round(tp_all / len(sub), 4) if len(sub) > 0 else 0.0,
            "recall_share": round(tp_all / total_gt_phantoms, 4) if total_gt_phantoms > 0 else 0.0,
            "suppressed_true_dips": int((sub["event_type"] == "demand_dip").sum()),
            "suppressed_true_delisted": int((sub["event_type"] == "delisted").sum()),
        }

    # Annual rupees recovered arithmetic from Top-20 confirmed alerts
    rupee_est = estimate_from_alerts_df(
        full_top20_df,
        eval_days=EVAL_HORIZON_DAYS,
        n_stores=len(store_ids),
    )

    results = {
        "eval_horizon_days": EVAL_HORIZON_DAYS,
        "eval_start_date": dates[eval_start].strftime("%Y-%m-%d"),
        "eval_end_date": dates[-1].strftime("%Y-%m-%d"),
        "total_ground_truth_phantom_rows": total_gt_phantoms,
        "ablation": ablation,
        "root_cause_breakdown": root_cause_breakdown,
        "rupee_recovery": asdict(rupee_est),
    }

    EVAL_RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if save_to_db:
        # Persist latest 7 days of scored alerts (without any ground truth columns!)
        recent_alert_cutoff = dates[-7].strftime("%Y-%m-%d")
        alerts_to_save = full_all_df[full_all_df["date"] >= recent_alert_cutoff].copy()
        conn = sqlite3.connect(DB_PATH)
        alerts_to_save.to_sql("daily_alerts", conn, if_exists="replace", index=False)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_alerts_store_date ON daily_alerts (store_id, date, in_top_20, rank);"
        )
        pd.DataFrame([{"payload_json": json.dumps(results)}]).to_sql(
            "eval_summary", conn, if_exists="replace", index=False
        )
        conn.commit()
        conn.close()

    return results


def print_evaluation_report(results: dict) -> None:
    """Print clean evaluation tables and rupee arithmetic to stdout."""
    print(
        f"\n=== Zero Days Evaluation ({results['eval_start_date']} to {results['eval_end_date']}, "
        f"{results['eval_horizon_days']} days) ==="
    )
    print("\n1. Ablation Benchmark (Top-20 Checks / Store / Day):")
    print(f"  {'Strategy':<26} {'Prec@20':>9} {'MeanSD P@20':>12} {'RowRec@20':>10} {'IncRec':>8} {'Dip FP':>8} {'Delist FP':>10}")
    print("  " + "-" * 87)
    labels = {
        "fixed_n7": "Fixed N=7 Baseline",
        "adaptive_poisson_only": "Adaptive Poisson Only",
        "zero_days_full": "Zero Days (Full Pipeline)",
    }
    for key, label in labels.items():
        m = results["ablation"][key]
        print(
            f"  {label:<26} "
            f"{m['precision_at_20']:>8.1%} "
            f"{m['mean_store_day_precision_at_20']:>11.1%} "
            f"{m['recall_at_20']:>10.1%} "
            f"{m['incident_recall']:>8.1%} "
            f"{m['dip_false_positives_in_top20']:>8,} "
            f"{m['delisted_false_positives_in_top20']:>10,}"
        )

    print("\n2. Root-Cause Breakdown (Peer Check Diagnostics):")
    print(f"  {'Tag':<12} {'Flagged':>9} {'In Top-20':>10} {'True Phantoms':>14} {'Tag Prec':>10} {'Dips Caught':>12} {'Delist Caught':>14}")
    print("  " + "-" * 85)
    for tag, d in results["root_cause_breakdown"].items():
        print(
            f"  {tag:<12} "
            f"{d['flagged_candidates']:>9,} "
            f"{d['in_top_20_count']:>10,} "
            f"{d['true_phantoms_flagged']:>14,} "
            f"{d['precision_within_tag']:>9.1%} "
            f"{d['suppressed_true_dips']:>12,} "
            f"{d['suppressed_true_delisted']:>14,}"
        )

    print()
    from src.rupee_estimator import RupeeRecoveryEstimate

    est = RupeeRecoveryEstimate(**results["rupee_recovery"])
    print(format_rupee_report(est))


if __name__ == "__main__":
    eval_results = run_evaluation(save_to_db=True)
    print_evaluation_report(eval_results)
