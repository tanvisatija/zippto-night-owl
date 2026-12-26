# 🦉 Zippto Night Owl — Are Late-Night Orders Making or Losing Money?

> **Verdict: Fix & Focus.** Today, Night Owl **loses ₹21.52 per order** (₹−6.32 lakh over 8 weeks) vs **+₹97.17/order** by day. Free delivery's headline **+14.85% lift is a novelty mirage** — it decayed from **+36.6% (Week 9) to −0.03% (Week 16, p = 0.99)** while destroying **₹24.73/order** in contribution margin. Yet a blanket shutdown wastes profitable demand: **restoring the ₹25 fee flips Bengaluru profitable (+₹7.64/order)** immediately, while Gurugram (−₹46.43) and Hyderabad (−₹43.29) require dark-store consolidation.

---

## 🔗 Deliverables

| Deliverable | Link |
|---|---|
| **Live Interactive Dashboard (Streamlit)** | Deployed from `app.py` (no login required — see link below after deployment) |
| **Full Report & 1-Page CFO Memo (PDF)** | [`reports/Zippto_Night_Owl_Report.pdf`](reports/Zippto_Night_Owl_Report.pdf) |
| **Standalone DuckDB SQL Queries (M1 + Q1–Q12)** | [`sql/zippto_queries.sql`](sql/zippto_queries.sql) |
| **End-to-End Audit & Analysis Pipeline** | [`scripts/`](scripts/) (`12/12` automated SQL ↔ Pandas assertions passing) |

---

## 📊 Key Findings at a Glance

![Contribution Margin Waterfall](reports/charts/02_unit_economics_waterfall.png)
![Experiment Novelty Decay](reports/charts/05_experiment_novelty_decay.png)

### 1. Unit Economics (Weeks 9–16, Since Launch)
- **Night (00:00–04:00 IST):** `29,343` orders | AOV **₹475.08** | Net Rev **₹113.71** | Rider **₹58** | Packaging **₹7** | Fixed Store Cost **₹70.23** (`896 × ₹2,300 = ₹20.61L`) → **CM = −₹21.52/order** (**₹−6.32L total**).
- **Day (04:00–24:00 IST):** `144,383` orders | AOV **₹575.30** | Net Rev **₹138.99** | Rider **₹34.81** | Packaging **₹7** → **CM = +₹97.17/order**.
- **Breakeven density:** Night CM *before* store cost is **+₹48.71/order** → needs **47.2 orders/store-night** (currently **32.8**).
- **Paid ₹25 fee scenario (ending free delivery):** Breakeven drops to **37.2 orders/store-night** → **Bengaluru turns profitable (`+₹7.64/order`, `+₹72.6K/8 wk`)**, Mumbai hits near-breakeven (`−₹1.11/order`), while Gurugram (`−₹46.43`) and Hyderabad (`−₹43.29`) remain deeply negative.

### 2. Free-Delivery A/B Experiment (n = 42,000)
- **All diagnostics pass:** SRM χ² = 0.915 (p = 0.339), City balance χ² = 2.406 (p = 0.493), Pre-launch A/A placebo p = 0.826, **100.0% fee compliance** (0 crossovers).
- **Pooled ITT lift:** `0.7467` vs `0.6501` night orders/user (**+14.85%**), **but weekly lift decays −4.26 pp/week (p = 0.0022)**: `+36.6% (W9)` → `+27.2% (W10)` → `+12.1% (W11)` → `+7.5% (W15, n.s.)` → **`−0.03% (W16, p = 0.994)`**.
- **Margin destruction:** CM before store drops **−₹24.73/order (−39.9%)** and **−₹12.48/assigned user (−31.0%, p < 10⁻⁴⁷)** = **−₹129.20 per incremental order**.

### 3. Data Quality Audit (M1)
| Issue | Rows Affected | Fix |
|---|---|---|
| City spelling & whitespace variants | 13 raw strings → 4 cities | Standardized (`BLR`/`Bangalore`/`bengaluru ` → `Bengaluru`, etc.); 0 store mismatches |
| Mixed UTC & IST timestamps | **102,224** raw rows (`legacy_pos`) | Added `+05:30`; **17,710** rows shift across the midnight window if missed |
| Duplicate `order_id` rows | **3,702** removed (`1,133` exact only) | Deduplicated *after* normalizing city & UTC→IST (all 3,702 pairs 100% identical) |
| Test orders (`is_test = True`) | **900** unique (`917` raw) | All `C_TEST_QA`, prefix `T`, ₹1.00 GMV — removed |
| Refund rows (`-R`, negative GMV) | **10,005** unique (`10,128` raw) | Linked to parent `order_id` (**exact 6.00h lag** flips 4,303 rows if using refund ts!) |
| Cancelled orders | **8,661** unique (`8,793` raw) | Excluded (clean delivered orders across 16 weeks = **316,981**) |

---

## 📋 The 12 Business Questions — Verified Answer Table

| # | Question | Verified Answer | SQL |
|---|---|---|---|
| 1 | Delivered orders after cleaning (16 weeks) | **316,981** | [Q1](sql/zippto_queries.sql) |
| 2 | Net GMV by city since launch (ranked) | **1. Bengaluru** ₹3,21,23,771.74 · **2. Mumbai** ₹2,91,64,027.49 · **3. Gurugram** ₹1,70,17,372.66 · **4. Hyderabad** ₹1,68,15,852.52 | [Q2](sql/zippto_queries.sql) |
| 3 | Night share of orders since launch (%) | **16.89%** (29,343 / 173,726) | [Q3](sql/zippto_queries.sql) |
| 4 | AOV (GMV): night / day since launch | **Night: ₹475.08** · **Day: ₹575.30** | [Q4](sql/zippto_queries.sql) |
| 5 | On-time % (delivered ≤ promised): night / day | **Night: 80.31%** · **Day: 66.58%** | [Q5](sql/zippto_queries.sql) |
| 6 | CM/order (incl. 0-order store-nights): night / day | **Night: −₹21.52** · **Day: +₹97.17** | [Q6](sql/zippto_queries.sql) |
| 7 | City with most negative CM per night order | **Hyderabad (−₹52.14 / night order)** | [Q7](sql/zippto_queries.sql) |
| 8 | Night repeat rate (≥2 night orders since launch) | **85.72%** (7,687 / 8,968 customers) | [Q8](sql/zippto_queries.sql) |
| 9 | Refund rate (refunded GMV % of GMV): night / day | **Night: 2.72%** · **Day: 1.81%** | [Q9](sql/zippto_queries.sql) |
| 10 | Duplicate order rows removed | **3,702** (naive raw exact match: 1,133) | [Q10](sql/zippto_queries.sql) |
| 11 | Raw rows with timestamps in UTC | **102,224** | [Q11](sql/zippto_queries.sql) |
| 12 | Experiment: night orders/user & % lift | **Free Delivery: 0.7467** · **Control: 0.6501** · **Lift: +14.85%** | [Q12](sql/zippto_queries.sql) |

---

## 🔮 Bonus Analyses (+30 pts)
1. **Do night users order more during the day?** **No.** DiD = `−0.053` orders/user (p = 0.089); controlled OLS = `−0.034` (p = 0.234); RCT causal check (FD vs Ctrl day orders) = `+0.033` (+0.95%, p = 0.275).
2. **4-week night demand forecast (23 Nov – 20 Dec 2026):** OLS Trend + Day-of-Week achieves **4.61% MAPE** (14-day backtest). Significant downward trend of **−7.4 orders/week (p < 0.0001)**, projecting **~3,436 → 3,281 orders/week** (below breakeven without intervention).
3. **"Ask the Data" Chat Assistant:** Built live inside the Streamlit dashboard (`app.py`) — powered by DuckDB SQL over the full cleaned 316,981-row dataset with transparent SQL display & custom SQL runner.

---

## 🚀 Reproduce Locally

```bash
pip install -r requirements.txt
# Place extracted Zippto Night Owl v1.1 CSV/JSON files inside ./raw/
python scripts/01_audit_data.py
python scripts/02_clean_and_analyze.py
python scripts/03_verify_sql.py          # Asserts 12/12 DuckDB SQL == Pandas
python scripts/05_build_dashboard_data.py
python scripts/04_generate_charts_and_report.py
streamlit run app.py
```

---

*Built by [Tanvi Satija](https://github.com/tanvisatija) · Data Analyst (Gen AI) Competition · December 2026*
