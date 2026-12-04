"""Zero Days — Store Manager Morning Shelf-Check Dashboard (RT-01, Team AIMLess).

Single-file Streamlit application that displays:
  1. Store & date selector in the sidebar, plus Annual Rupees Recovered arithmetic
     and offline evaluation metrics (`evaluate.py`).
  2. Today's budget-constrained Top-20 "go check this shelf" ranked checklist,
     each with a plain-English reason and peer-corroborated `root_cause` tag.
  3. Interactive Plotly dual-series chart (Daily Units Sold vs System On-Hand
     Stock) with the active zero-sales streak highlighted when a SKU is clicked.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DAILY_CHECK_BUDGET, DB_PATH, EVAL_RESULTS_PATH  # noqa: E402

st.set_page_config(
    page_title="Zero Days — Phantom Stock-Out Detector",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle, high-contrast operational styling (restrained palette, zero clutter)
st.markdown(
    """
    <style>
      .block-container { padding-top: 2.8rem; padding-bottom: 1.8rem; }
      section[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }
      section[data-testid="stSidebar"] hr { margin: 0.7rem 0; }
      div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 10px 14px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
      }
      .zd-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.02em;
      }
      .zd-badge-header { background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; }
      .zd-pill-phantom { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }
      .zd-pill-uncertain { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
      .zd-pill-demand_dip { background: #F0F9FF; color: #0369A1; border: 1px solid #BAE6FD; }
      .zd-pill-delisted { background: #F1F5F9; color: #475569; border: 1px solid #CBD5E1; }
      .zd-evidence-box {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 12px 16px;
        margin-top: 8px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=60)
def load_stores_and_dates() -> tuple[pd.DataFrame, list[str]]:
    """Load store metadata and available scored alert dates from SQLite."""
    conn = sqlite3.connect(DB_PATH)
    stores = pd.read_sql_query("SELECT * FROM stores ORDER BY store_id", conn)
    dates_df = pd.read_sql_query(
        "SELECT DISTINCT date FROM daily_alerts ORDER BY date DESC", conn
    )
    conn.close()
    return stores, dates_df["date"].tolist()


@st.cache_data(ttl=60)
def load_store_day_alerts(store_id: str, date_str: str) -> pd.DataFrame:
    """Load ranked Top-20 alerts and suppressed candidates for one store-day."""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        """
        SELECT *
        FROM daily_alerts
        WHERE store_id = ? AND date = ?
        ORDER BY in_top_20 DESC, rank ASC, priority_score DESC
        """,
        conn,
        params=(store_id, date_str),
    )
    conn.close()
    return df


@st.cache_data(ttl=60)
def load_sku_history(store_id: str, sku_id: str, end_date: str, lookback_days: int = 60) -> pd.DataFrame:
    """Fetch trailing daily units_sold and system on_hand for Plotly drill-down."""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        """
        SELECT date, units_sold, on_hand, promo_flag, holiday_flag
        FROM recent_daily_sales
        WHERE store_id = ? AND sku_id = ? AND date <= ?
        ORDER BY date DESC
        LIMIT ?
        """,
        conn,
        params=(store_id, sku_id, end_date, lookback_days),
    )
    conn.close()
    return df.sort_values("date").reset_index(drop=True)


@st.cache_data(ttl=60)
def load_eval_results() -> dict | None:
    """Load offline evaluation summary (never touches raw ground truth)."""
    if EVAL_RESULTS_PATH.exists():
        return json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
    if DB_PATH.exists():
        conn = sqlite3.connect(DB_PATH)
        try:
            row = pd.read_sql_query("SELECT payload_json FROM eval_summary LIMIT 1", conn)
            if not row.empty:
                return json.loads(row.iloc[0]["payload_json"])
        except Exception:
            return None
        finally:
            conn.close()
    return None


def build_sales_vs_stock_chart(
    history_df: pd.DataFrame,
    sku_row: pd.Series,
) -> go.Figure:
    """Create a clean dual-axis Plotly chart highlighting the active Zero Days streak."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=history_df["date"],
            y=history_df["units_sold"],
            name="Daily Units Sold",
            marker_color="#2563EB",
            opacity=0.82,
            hovertemplate="Date: %{x}<br>Units Sold: %{y}<extra></extra>",
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=history_df["date"],
            y=history_df["on_hand"],
            name="System On-Hand Stock",
            mode="lines+markers",
            line=dict(color="#EA580C", width=2.5),
            marker=dict(size=4),
            hovertemplate="Date: %{x}<br>System On-Hand: %{y} units<extra></extra>",
        ),
        secondary_y=True,
    )

    streak_days = int(sku_row["zero_streak_days"])
    if streak_days > 0 and len(history_df) >= 1:
        end_dt = pd.to_datetime(history_df["date"].iloc[-1])
        start_dt = end_dt - pd.Timedelta(days=max(0, streak_days - 1))
        fig.add_vrect(
            x0=start_dt.strftime("%Y-%m-%d"),
            x1=end_dt.strftime("%Y-%m-%d"),
            fillcolor="rgba(220, 38, 38, 0.12)",
            line_width=1,
            line_dash="dot",
            line_color="#DC2626",
            annotation_text=f" {streak_days} Zero Days (Stock: {int(sku_row['on_hand'])})",
            annotation_position="top left",
            annotation_font=dict(color="#B91C1C", size=12),
        )

    fig.update_layout(
        title=dict(
            text=f"{sku_row['sku_id']} — {sku_row['sku_name']} ({sku_row['category']})",
            font=dict(size=16, color="#0F172A"),
            x=0.0,
        ),
        height=390,
        margin=dict(l=10, r=10, t=48, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_yaxes(
        title_text="Units Sold / Day",
        rangemode="tozero",
        gridcolor="#F1F5F9",
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="System On-Hand (Units)",
        rangemode="tozero",
        showgrid=False,
        secondary_y=True,
    )
    return fig


def render_sidebar(stores_df: pd.DataFrame, avail_dates: list[str], eval_data: dict | None) -> tuple[str, str, bool]:
    """Render store selector, rupee recovery arithmetic, and eval benchmark."""
    st.sidebar.markdown("## Zero Days Control Panel")
    st.sidebar.caption("RT-01 • Team AIMLess • 20-shelf daily cap")

    store_labels = {
        row["store_id"]: (
            f"{row['store_id']} — {row['store_name']} "
            f"({row['format']} | {row['city_tier']} | C{row['cluster_id']})"
        )
        for _, row in stores_df.iterrows()
    }
    selected_store = st.sidebar.selectbox(
        "Select Store",
        options=list(store_labels.keys()),
        format_func=lambda sid: store_labels[sid],
    )
    selected_date = st.sidebar.selectbox(
        "Inspection Date",
        options=avail_dates,
        index=0,
    )
    show_suppressed = st.sidebar.checkbox(
        "Show suppressed & uncertain candidates",
        value=False,
        help="Inspect candidates filtered out by cross-store and sibling-SKU peer checks.",
    )

    st.sidebar.divider()
    st.sidebar.markdown("### Annual Rupees Recovered")
    if eval_data and "rupee_recovery" in eval_data:
        r = eval_data["rupee_recovery"]
        st.sidebar.metric(
            label="Chain-Wide Annual Margin Recovery",
            value=f"₹{r['annual_rupees_recovered']:,.0f}",
            delta=f"{r['unique_confirmed_phantoms_in_eval']:,} phantoms / {r['eval_days']}d",
        )
        st.sidebar.code(
            f"{r['confirmed_phantoms_annualized']:,.1f} phantoms/yr\n"
            f"× {r['avg_units_at_risk']:.2f} avg units\n"
            f"× ₹{r['avg_unit_price']:,.0f} avg price\n"
            f"× {r['avg_margin_pct'] * 100:.1f}% margin\n"
            f"= ₹{r['annual_rupees_recovered']:,.0f} / yr",
            language=None,
        )
    else:
        st.sidebar.info("Run `python src/evaluate.py` to populate recovery math.")

    st.sidebar.divider()
    st.sidebar.markdown("### Evaluation Metrics (`evaluate.py`)")
    if eval_data and "ablation" in eval_data:
        zd = eval_data["ablation"]["zero_days_full"]
        f7 = eval_data["ablation"]["fixed_n7"]
        p_lift = (zd["precision_at_20"] - f7["precision_at_20"]) * 100.0
        col_a, col_b = st.sidebar.columns(2)
        col_a.metric(
            "Precision@20",
            f"{zd['precision_at_20']:.1%}",
            delta=f"+{p_lift:.1f} pts vs N=7",
        )
        col_b.metric(
            "Incident Recall",
            f"{zd['incident_recall']:.1%}",
            delta=f"Row: {zd['recall_at_20']:.1%}",
        )

        dip_caught = eval_data["root_cause_breakdown"]["demand_dip"]["suppressed_true_dips"]
        del_caught = eval_data["root_cause_breakdown"]["delisted"]["suppressed_true_delisted"]
        st.sidebar.caption(
            f"Over {eval_data['eval_horizon_days']}d (750 store-days), peer check "
            f"suppressed **{dip_caught:,}** demand-dip and **{del_caught:,}** "
            f"delisted false positives before reaching managers."
        )
    else:
        st.sidebar.info("Run `python src/evaluate.py` to populate metrics.")

    return selected_store, selected_date, show_suppressed


def main() -> None:
    if not DB_PATH.exists():
        st.error("Database not found at `data/zero_days.db`.")
        st.code("py src/generate_data.py\npy src/evaluate.py", language="bash")
        return

    try:
        stores_df, avail_dates = load_stores_and_dates()
    except Exception:
        st.warning("Scored alerts table not populated yet. Run the pipeline first:")
        st.code("py src/generate_data.py\npy src/evaluate.py", language="bash")
        return

    if not avail_dates:
        st.warning("No scored alerts found. Run `py src/evaluate.py` first.")
        return

    eval_data = load_eval_results()
    selected_store, selected_date, show_suppressed = render_sidebar(
        stores_df, avail_dates, eval_data
    )

    store_meta = stores_df.loc[stores_df["store_id"] == selected_store].iloc[0]
    all_alerts = load_store_day_alerts(selected_store, selected_date)

    top20 = all_alerts[all_alerts["in_top_20"] == 1].copy()
    suppressed = all_alerts[all_alerts["root_cause"].isin(["demand_dip", "delisted"])].copy()

    # Header
    st.markdown(
        '<span class="zd-badge zd-badge-header">RT-01 • Team AIMLess • Morning Shelf Audit</span>',
        unsafe_allow_html=True,
    )
    st.title("Zero Days — Phantom Stock-Out Detector")
    st.caption(
        f"**{store_meta['store_id']} — {store_meta['store_name']}** · "
        f"{store_meta['format']} · {store_meta['city_tier']} · "
        f"Cluster {int(store_meta['cluster_id'])} · Date: **{selected_date}**"
    )

    # Top KPI Strip
    k1, k2, k3, k4 = st.columns(4)
    confirmed_count = int((top20["root_cause"] == "phantom").sum())
    rupees_top20 = float(top20["rupees_at_risk"].sum()) if not top20.empty else 0.0
    k1.metric("Daily Check Budget", f"{len(top20)} / {DAILY_CHECK_BUDGET}")
    k2.metric("Confirmed Phantoms", f"{confirmed_count}")
    k3.metric("Stock Value at Risk (Top 20)", f"₹{rupees_top20:,.0f}")
    k4.metric("Decoys Suppressed Today", f"{len(suppressed)}")

    # Table View
    display_df = all_alerts.copy() if show_suppressed else top20.copy()
    if display_df.empty:
        st.success("No phantom stock-out candidates flagged for this store and date.")
        return

    table_view = pd.DataFrame(
        {
            "#": display_df["rank"].apply(lambda r: str(int(r)) if r > 0 else "—"),
            "SKU": display_df["sku_id"],
            "Product": display_df["sku_name"],
            "Category": display_df["category"],
            "Tag": display_df["root_cause"],
            "Zero / N": display_df.apply(
                lambda r: f"{int(r['zero_streak_days'])}d / {int(r['adaptive_n'])}d", axis=1
            ),
            "Prob": display_df["effective_phantom_prob"].apply(lambda p: f"{p:.0%}"),
            "₹ at Risk": display_df["rupees_at_risk"],
            "Plain-English Reason": display_df["reason"],
        }
    )

    st.subheader(
        f"Morning Shelf-Check List ({len(top20)} Priority Checks"
        + (f" + {len(all_alerts) - len(top20)} Suppressed/Overflow)" if show_suppressed else ")")
    )
    st.caption("Click any row below (or use the SKU selector) to inspect its 60-day sales vs. system stock chart.")

    table_height = min(400, max(220, 42 + len(table_view) * 35))
    event = st.dataframe(
        table_view,
        hide_index=True,
        width="stretch",
        height=table_height,
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "#": st.column_config.TextColumn(width=38),
            "SKU": st.column_config.TextColumn(width=80),
            "Product": st.column_config.TextColumn(width=190),
            "Category": st.column_config.TextColumn(width=120),
            "Tag": st.column_config.TextColumn(width=76),
            "Zero / N": st.column_config.TextColumn(width=72),
            "Prob": st.column_config.TextColumn(width=54),
            "₹ at Risk": st.column_config.NumberColumn(format="₹%,.0f", width=78),
            "Plain-English Reason": st.column_config.TextColumn(width=340),
        },
    )

    # Determine selected SKU from row click or fallback dropdown
    selected_rows = event.selection.rows if event and hasattr(event, "selection") else []
    sku_options = display_df["sku_id"].tolist()
    sku_label_map = {
        row["sku_id"]: f"#{int(row['rank']) if row['rank'] > 0 else '—'} | {row['sku_id']} — {row['sku_name']} [{row['root_cause']}]"
        for _, row in display_df.iterrows()
    }

    if selected_rows:
        clicked_idx = selected_rows[0]
        default_sku_idx = clicked_idx if clicked_idx < len(sku_options) else 0
    else:
        default_sku_idx = 0

    st.divider()
    col_hdr, col_sel = st.columns([2, 2])
    col_hdr.subheader("SKU Sales vs. System Stock Drill-Down")
    selected_sku = col_sel.selectbox(
        "Inspect SKU",
        options=sku_options,
        index=default_sku_idx,
        format_func=lambda k: sku_label_map[k],
        label_visibility="collapsed",
    )

    sku_row = display_df.loc[display_df["sku_id"] == selected_sku].iloc[0]
    history_df = load_sku_history(selected_store, selected_sku, selected_date, lookback_days=60)

    fig = build_sales_vs_stock_chart(history_df, sku_row)
    st.plotly_chart(fig, width="stretch")

    # Peer Corroboration Evidence Panel
    rc = str(sku_row["root_cause"])
    st.markdown(
        f'<div class="zd-evidence-box">'
        f'<strong>Diagnostic Tag:</strong> <span class="zd-badge zd-pill-{rc}">{rc}</span> &nbsp;·&nbsp; '
        f'<strong>Diagnosis:</strong> {sku_row["reason"]}'
        f'</div>',
        unsafe_allow_html=True,
    )

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Pre-Streak Daily Rate", f"{sku_row['expected_daily_rate']:.2f} / day")
    e2.metric("Adaptive Threshold (N)", f"{int(sku_row['adaptive_n'])} days", delta=f"Streak: {int(sku_row['zero_streak_days'])}d")
    e3.metric(
        "Cluster Peer Stores",
        f"{sku_row['peer_store_ratio']:.0%}",
        delta=f"{int(sku_row['active_peer_stores'])} active peers",
    )
    e4.metric(
        "Category Sibling SKUs",
        f"{sku_row['sibling_sku_ratio']:.0%}",
        delta=f"{int(sku_row['active_siblings'])} siblings",
    )


if __name__ == "__main__":
    main()
