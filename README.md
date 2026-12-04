# Zero Days — Phantom Stock-Out Detector

**Hackathon Submission • Problem ID: RT-01 • Team: AIMLess**

> **Problem Statement:** Across 25 retail stores and ~800 SKUs each, system inventory often shows positive on-hand stock even when a shelf is physically empty due to theft, damage, or misplacement—blocking automated reorders for weeks. Because store managers can only inspect **20 shelves per store per morning**, naive alerts drown them in false positives on slow-moving items and chain-wide dips. **Zero Days** isolates genuine store-level phantom stock-outs and ranks the exact Top-20 shelves worth walking to every morning.

**Why "Zero Days"?** The name refers to the core physical anomaly signal: **consecutive zero-sales days while system stock stays above zero.**

---

## Dashboard Preview

### Morning Shelf-Check List & Financial Impact
![Zero Days Dashboard Overview](docs/dashboard_overview.png)

### SKU Sales vs. System Stock Drill-Down & Peer Evidence
![Zero Days SKU Sales vs System Stock Drill-Down](docs/sku_drilldown.png)

---

## What's Different

A naive fixed rule like *"flag any SKU with 7 consecutive zero-sales days"* fails in both directions: slow-moving items naturally hit 7 zero-sales days by chance and flood the 20-check budget, while fast-moving staples lose days of revenue before crossing day 7. **Zero Days** replaces that fixed rule with three compounding ideas:

1. **Per-SKU Adaptive Threshold ($N_i$) + Pre-Streak Anchoring:** Every SKU-store gets an 8-week seasonal/promo-adjusted expected rate $\hat{\lambda}_i$ anchored strictly *before* the current zero streak began (preventing baseline contamination), and sets its own surprise threshold $N_i = \lceil -\ln(\alpha) / \hat{\lambda}_i \rceil$ with multiple-testing calibration ($\alpha = 0.0005$).
2. **Cross-Store & Cross-SKU Peer Corroboration:** Before bothering a manager, each flagged SKU is checked against (a) the same SKU in cluster peer stores (`cluster_id`) and (b) sibling SKUs in the same store & category—automatically downgrading chain-wide `delisted` items and category-wide `demand_dip` events so only true store-specific `phantom` anomalies consume the 20-check budget.
3. **Bayesian Expected-Value Ranking:** Converts the Poisson zero-streak tail probability via Bayes' rule into $P(\text{phantom} \mid \text{zero streak})$ and multiplies by rupees at risk (`on_hand × unit_price`), filling the hard **20 checks/store/day** budget with the highest-value real phantoms.

---

## Architecture

```mermaid
flowchart LR
    G["generate_data.py<br/>(18 mo × 800 SKUs × 25 stores)"] --> DB["SQLite + daily_panel.npz<br/>(Sales, On-Hand, Stores, Promos)"]
    G -. "Air-gapped<br/>(eval only)" .-> GT["data/ground_truth_phantom.csv"]
    DB --> B["baseline.py<br/>(Pre-streak 8-wk expected rate)"]
    B --> Z["zero_streak_test.py<br/>(Adaptive N_i + Poisson + Bayes)"]
    Z --> P["peer_check.py<br/>(Cluster stores + sibling SKUs)"]
    P --> R["ranker.py<br/>(P(phantom) × ₹ at risk, Top 20)"]
    R --> E["rupee_estimator.py<br/>(Annual ₹ recovered arithmetic)"]
    R --> A["app/manager_app.py<br/>(Streamlit + Plotly Dashboard)"]
    E --> A
    R --> EV["evaluate.py<br/>(Precision@20, Recall, Ablation)"]
    GT --> EV
    EV --> A
```

### Repository Structure

```text
zero-days/
├── app/
│   └── manager_app.py             # Single-file Streamlit + Plotly manager dashboard
├── data/
│   └── sample/                    # Tracked schema samples (full DB/NPZ gitignored)
├── docs/
│   ├── dashboard_overview.png     # Dashboard preview screenshot
│   └── sku_drilldown.png          # Plotly sales-vs-stock drill-down screenshot
├── src/
│   ├── config.py                  # Central paths, hyperparameters & dataset schemas
│   ├── generate_data.py           # Vectorized 18-month synthetic retail generator
│   ├── baseline.py                # Pre-streak 8-week seasonal/promo baseline model
│   ├── zero_streak_test.py        # Per-SKU adaptive Poisson test & Bayesian score
│   ├── peer_check.py              # Cross-store & category-sibling corroboration
│   ├── ranker.py                  # Value ranker enforcing 20-check/store/day budget
│   ├── rupee_estimator.py         # Auditable annual rupees-recovered arithmetic
│   └── evaluate.py                # Air-gapped scoring harness & ablation suite
├── tests/
│   ├── test_zero_streak_test.py
│   ├── test_peer_check.py
│   └── test_ranker.py
├── pytest.ini
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Verified Evaluation Results

Evaluated over **30 days across 25 stores (750 store-days)** against air-gapped hidden `ground_truth_phantom` labels (never accessed by any detection module):

### 1. Ablation Benchmark (Top-20 Checks / Store / Day)

| Strategy | Precision@20 | Mean Store-Day P@20 | Row Recall@20 | Incident Recall | Demand-Dip FPs in Top-20 | Delisted FPs in Top-20 |
|---|---:|---:|---:|---:|---:|---:|
| Fixed `N=7` Baseline | 7.9% | 7.9% | 19.5% | 32.4% | 3,160 | 703 |
| Adaptive Poisson Only | 17.4% | 20.3% | 35.0% | 60.6% | 7,665 | 1,837 |
| **Zero Days (Full Pipeline)** | **88.2%** | **83.5%** | **50.8%** | **71.2%** | **13** | **2** |

### 2. Peer Check Root-Cause Suppression

| Diagnostic Tag | Flagged Candidates | Placed in Top-20 | True Phantoms | Tag Precision | True Dips Suppressed | True Delistings Suppressed |
|---|---:|---:|---:|---:|---:|---:|
| `phantom` | 3,517 | 3,517 | 3,101 | **88.2%** | 13 | 2 |
| `uncertain` | 175 | 0 | 5 | 2.9% | 48 | 36 |
| `demand_dip` | 11,757 | **0** | 10 | 0.1% | **11,423** | 0 |
| `delisted` | 3,280 | **0** | 0 | 0.0% | 5 | **3,257** |

### 3. Annual Rupees Recovered (Explicit Arithmetic)

- **Confirmed phantom incidents caught (30d across 25 stores):** `425`
- **Annualized incidents (`× 365 / 30`):** `425 × 12.17 = 5,170.8 / yr`
- **Average stuck units per phantom:** `27.52 units`
- **Average SKU price & gross margin:** `₹326.56` & `24.2%`
- **Annual Margin Recovered:** `5,170.8 × 27.52 × ₹326.56 × 0.242` = **`₹11,255,902.96 / year`** (~₹1.13 Cr)

---

## How to Run

### 1. Install Dependencies (100% Free & Open-Source)
```bash
pip install -r requirements.txt
```

### 2. Generate Dataset, Evaluate & Launch Dashboard
*(On Windows, use `py` if `python` points to the Microsoft Store alias.)*

```bash
python src/generate_data.py
python src/evaluate.py
streamlit run app/manager_app.py
```

### 3. Run Unit Tests
```bash
pytest -v
```

> **Plugging in the Organizer's Real Dataset:** All expected column names (`SCHEMA_STORES`, `SCHEMA_SKUS`, `SCHEMA_SALES_INVENTORY`, `SCHEMA_PROMO_CALENDAR`) and data paths live in [`src/config.py`](src/config.py), allowing real retail CSVs to drop into the exact same pipeline with minimal loader adaptation.
