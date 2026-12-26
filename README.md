# 🦉 Zippto Night Owl — Are Late-Night Orders Making or Losing Money?

[![Live Dashboard](https://img.shields.io/badge/Live_Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://zippto-night-owl-5ajqdstk85uha3q3zndgjg.streamlit.app/)
[![Report PDF](https://img.shields.io/badge/Report_%26_CFO_Memo-10--Page_PDF-4F46E5)](reports/Zippto_Night_Owl_Report.pdf)
[![SQL Verified](https://img.shields.io/badge/DuckDB_SQL-12%2F12_Exact_Match-0D9488)](sql/zippto_queries.sql)

> **Executive Verdict: Fix & Focus.** Today, Night Owl **loses ₹21.52 per order** (**₹−6.32 lakh over 8 weeks**) vs **+₹97.17/order** by day. Free delivery's headline **+14.85% lift is a novelty mirage** — it decayed from **+36.6% (Week 9) to −0.03% (Week 16, p = 0.994)** while destroying **₹24.73/order** in contribution margin. Yet a blanket shutdown wastes profitable demand: **restoring the ₹25 fee flips Bengaluru profitable (+₹7.64/order, +₹72.6K/8 wk)** immediately, while Gurugram (−₹46.43) and Hyderabad (−₹43.29) require dark-store consolidation.

---

## 🔗 Quick Links (All Public, Zero Login)

| Deliverable | Link |
|---|---|
| **Live Interactive Dashboard (Streamlit)** | [zippto-night-owl-5ajqdstk85uha3q3zndgjg.streamlit.app](https://zippto-night-owl-5ajqdstk85uha3q3zndgjg.streamlit.app/) |
| **Full Report & 1-Page CFO Memo (PDF)** | [`reports/Zippto_Night_Owl_Report.pdf`](reports/Zippto_Night_Owl_Report.pdf) *(standalone CFO Memo on Page 2)* |
| **Standalone DuckDB SQL Queries (M1 + Q1–Q12)** | [`sql/zippto_queries.sql`](sql/zippto_queries.sql) |
| **Verification & Analysis Pipeline** | [`scripts/`](scripts/) (`scripts/03_verify_sql.py` asserts **12/12 exact SQL ↔ Pandas parity**) |

---

## 📌 CFO Decision Summary (TL;DR)

| Option (8 Weeks / 56 Nights) | Night Stores | Est. Orders | CM Pre-Store | Fixed Store Cost | Net Night CM | Δ vs Status Quo |
|---|---:|---:|---:|---:|---:|---:|
| Status Quo (50% free fee, 4 cities) | 16 | 29,343 | ₹14.29 L | ₹20.61 L | **−₹6.32 L** | — |
| A. End free fee only (100% ₹25) | 16 | 27,305 | ₹16.93 L | ₹20.61 L | −₹3.68 L | +₹2.63 L |
| **B. End free fee + cut GGN/HYD 4 → 2 stores\*** | **12** | **27,305** | **₹16.93 L** | **₹15.46 L** | **+₹1.47 L** | **+₹7.78 L** |
| C. Full shutdown of Night Owl | 0 | 0 | ₹0.00 L | ₹0.00 L | ₹0.00 L | +₹6.32 L |

*\*Assumes 100% demand retained across remaining 2 consolidated stores/city (even at 20% churn, Option B remains net positive ~+₹0.27L/8 wk). Retiring `NIGHT15` (18.1% share, ₹59.82 avg discount, zero AOV lift) adds ~₹0.7L extra upside.*

---

## 📊 Key Visuals

### 1. Data Cleaning Funnel & Duplicate Trap (M1)
![Data Cleaning Waterfall](reports/charts/01_data_cleaning_waterfall.png)

### 2. Contribution Margin Waterfall: Day vs Night (M2)
![Contribution Margin Waterfall](reports/charts/02_unit_economics_waterfall.png)

### 3. Free-Delivery Novelty Decay & Margin Destruction (M4)
![Experiment Novelty Decay](reports/charts/05_experiment_novelty_decay.png)

### 4. Bonus: 4-Week Night Demand Forecast (W17–W20, MAPE 4.61%)
![4-Week Night Demand Forecast](reports/charts/08_bonus_forecast.png)

---

## 📋 The 12 Business Questions — Verified Answer Table

| # | Question | Verified Answer | SQL |
|---|---|---|---|
| Q1 | Delivered orders after cleaning (all 16 weeks) | **316,981** | [Q1](sql/zippto_queries.sql) |
| Q2 | Net GMV by city since launch (ranked) | **1. Bengaluru** ₹3,21,23,771.74 · **2. Mumbai** ₹2,91,64,027.49 · **3. Gurugram** ₹1,70,17,372.66 · **4. Hyderabad** ₹1,68,15,852.52 | [Q2](sql/zippto_queries.sql) |
| Q3 | Share of orders since launch that are night (%) | **16.89%** (29,343 / 173,726) | [Q3](sql/zippto_queries.sql) |
| Q4 | Average order value (GMV): night / day | **Night: ₹475.08** · **Day: ₹575.30** | [Q4](sql/zippto_queries.sql) |
| Q5 | On-time % (delivered ≤ promised): night / day | **Night: 80.31%** · **Day: 66.58%** | [Q5](sql/zippto_queries.sql) |
| Q6 | CM/order (incl. 0-order store-nights): night / day | **Night: −₹21.52** · **Day: +₹97.17** *(refund-adj: −₹24.36 / +₹94.88)* | [Q6](sql/zippto_queries.sql) |
| Q7 | City with most negative CM per night order | **Hyderabad (−₹52.14 / night order)** | [Q7](sql/zippto_queries.sql) |
| Q8 | Night repeat rate (≥2 night orders since launch) | **85.72%** (7,687 / 8,968 customers) | [Q8](sql/zippto_queries.sql) |
| Q9 | Refund rate (refunded GMV % of GMV): night / day | **Night: 2.72%** · **Day: 1.81%** | [Q9](sql/zippto_queries.sql) |
| Q10 | Duplicate order rows removed | **3,702** *(naive raw exact match: 1,133)* | [Q10](sql/zippto_queries.sql) |
| Q11 | Raw rows with timestamps stamped in UTC | **102,224** *(100% `legacy_pos`)* | [Q11](sql/zippto_queries.sql) |
| Q12 | Experiment: night orders/user & % lift | **FD: 0.7467** · **Control: 0.6501** · **Lift: +14.85%** | [Q12](sql/zippto_queries.sql) |

---

## 🔍 Three Subtle Traps Caught (M1 & M7 AI Judgment)

1. **Duplicate ordering trap (`1,133` vs `3,702`):** Running `drop_duplicates()` before normalizing `city` and converting UTC → IST misses **2,569 duplicate orders**. After normalization, all 3,702 duplicate `order_id` pairs (multiplicity = 2) are 100% identical.
2. **UTC midnight boundary trap (`102,224` rows):** `legacy_pos` rows end in `Z` (UTC). Forgetting `+05:30` misclassifies **17,710 rows** across the 00:00–04:00 IST night window. *(DuckDB trap caught: `read_csv_auto` auto-coerced `created_at` to `TIMESTAMPTZ`, stripping `'Z'`, so we enforced `types={'created_at': 'VARCHAR'}`.)*
3. **Exact 6.00-hour refund lag trap:** Every single refund (`10,005` unique) is stamped **exactly +6.00 hours** after its parent order. Joining on refund timestamp instead of parent `order_id` misattributes **4,303 refunds** across night/day and **33 across launch**.

---

## 🧪 Experiment Diagnostics & Bonus Analyses (+30 pts)

- **Diagnostics:** SRM χ² = `0.915` (p = `0.339`) · City balance χ² = `2.406` (p = `0.493`) · Pre-launch A/A placebo p = `0.826` · **100.0% fee compliance** (0 crossovers) · Cluster-robust OLS confirms AOV flat (+₹0.99, p = `0.708`) and CM loss (−₹24.73/ord, p < 10⁻¹⁰).
- **Bonus 1 — Daytime habit spillover:** **None.** DiD = `−0.053` ord/user (p = `0.089`); controlled OLS = `−0.034` (p = `0.234`); RCT causal check (FD vs Ctrl day orders) = `+0.033` (+0.95%, p = `0.275`).
- **Bonus 2 — 4-week night demand forecast (23 Nov – 20 Dec 2026):** OLS Trend + DOW achieves **4.61% MAPE** (14-day backtest) and detects a significant downward trend of **−7.4 orders/week (p < 0.0001)**.
- **Bonus 3 — "Ask the Data" chat:** Live inside the [Streamlit dashboard](https://zippto-night-owl-5ajqdstk85uha3q3zndgjg.streamlit.app/), executing transparent DuckDB SQL over all 316,981 cleaned rows + custom SQL runner.

---

## 🚀 Reproduce Locally

```bash
pip install -r requirements.txt
# Extract Zippto Night Owl v1.1 dataset into ./raw/
python scripts/01_audit_data.py
python scripts/02_clean_and_analyze.py
python scripts/03_verify_sql.py          # Asserts 12/12 DuckDB SQL == Pandas
python scripts/05_build_dashboard_data.py
python scripts/04_generate_charts_and_report.py
streamlit run app.py
```

---

*Built by [Tanvi Satija](https://github.com/tanvisatija) · Data Analyst (Gen AI) Competition · December 2026*
