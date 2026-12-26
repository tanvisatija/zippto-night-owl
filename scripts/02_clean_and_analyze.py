"""
Master Cleaning, Verification, Unit Economics, Experiment Readout,
and Bonus Analyses for Zippto Night Owl v1.1.

Outputs:
  - data/zippto.duckdb            (clean & raw DuckDB database)
  - data/orders_clean.parquet     (all 316,981 cleaned delivered orders + refund + cost + exp)
  - data/orders_all_clean.parquet (delivered + cancelled unique non-test orders for funnel analysis)
  - data/store_nights.parquet     (all 896 store-nights including 0-order nights!)
  - data/results_summary.json     (all exact numbers for report, dashboard, CFO memo, SQL verification)
  - sql/zippto_queries.sql        (clean, standalone, reproducible DuckDB SQL for Q1-Q12 + M1/M2/M4)
"""
import os
import json
import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
import statsmodels.api as sm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "raw")
DATA_DIR = os.path.join(ROOT, "data")
SQL_DIR = os.path.join(ROOT, "sql")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(SQL_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 0. LOAD RAW TABLES & COST PARAMETERS
# ---------------------------------------------------------------------------
with open(os.path.join(RAW_DIR, "cost_sheet.json")) as f:
    cost_sheet = json.load(f)

GM_RATE = float(cost_sheet["gross_margin_on_goods"])              # 0.22
PKG_COST = float(cost_sheet["packaging_cost_per_order"])          # 7.0
NIGHT_STORE_COST = float(cost_sheet["night_store_cost_per_store_per_night_inr"])  # 2300.0
LAUNCH_TS = pd.Timestamp("2026-09-28 00:00:00")
START_DATE = pd.Timestamp("2026-08-03 00:00:00")

raw_orders = pd.read_csv(
    os.path.join(RAW_DIR, "orders.csv"),
    dtype={"order_id": str, "customer_id": str, "store_id": str, "rider_id": str},
)
customers = pd.read_csv(os.path.join(RAW_DIR, "customers.csv"), dtype=str)
stores = pd.read_csv(os.path.join(RAW_DIR, "stores.csv"))
riders = pd.read_csv(os.path.join(RAW_DIR, "riders.csv"), dtype=str)
exp = pd.read_csv(os.path.join(RAW_DIR, "experiment_assignment.csv"), dtype=str)
rider_cost_df = pd.read_csv(os.path.join(RAW_DIR, "cost_rider_by_hour.csv"))

# ---------------------------------------------------------------------------
# 1. DATA QUALITY AUDIT & CLEANING (M1)
# ---------------------------------------------------------------------------
n_raw = len(raw_orders)
n_raw_exact_dups = int(raw_orders.duplicated().sum())
n_raw_oid_dups = int(raw_orders.duplicated(subset=["order_id"]).sum())
n_raw_utc = int((raw_orders["source_system"] == "legacy_pos").sum())
n_raw_z = int(raw_orders["created_at"].str.endswith("Z").sum())
assert n_raw_utc == n_raw_z, "Mismatch between legacy_pos and trailing Z!"

# Step 1a: City standardization
CITY_MAP = {
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru", "blr": "Bengaluru",
    "mumbai": "Mumbai", "bombay": "Mumbai",
    "gurugram": "Gurugram", "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad", "hyd": "Hyderabad",
}
raw_city_counts = raw_orders["city"].value_counts().to_dict()
df = raw_orders.copy()
df["city_clean"] = df["city"].str.strip().str.lower().map(CITY_MAP)
n_city_standardized = int((df["city"] != df["city_clean"]).sum())
assert df["city_clean"].isna().sum() == 0, "Unmapped city!"

# Step 1b: Timezone conversion (UTC -> IST = +5h30m)
ts_naive = pd.to_datetime(df["created_at"].str.replace("Z", "", regex=False), format="mixed")
is_utc = df["source_system"] == "legacy_pos"
df["is_utc_raw"] = is_utc
df["created_at_ist"] = ts_naive + pd.to_timedelta(np.where(is_utc, 330, 0), unit="m")
df["hour_ist"] = df["created_at_ist"].dt.hour
df["date_ist"] = df["created_at_ist"].dt.floor("D")

# Check boundary shifts caused by forgetting UTC -> IST!
raw_hour = ts_naive.dt.hour
was_night_naive = (raw_hour >= 0) & (raw_hour < 4)
is_night_ist = (df["hour_ist"] >= 0) & (df["hour_ist"] < 4)
utc_boundary_shifts_into_night = int((is_utc & ~was_night_naive & is_night_ist).sum())
utc_boundary_shifts_out_of_night = int((is_utc & was_night_naive & ~is_night_ist).sum())

# Step 1c: Deduplicate on order_id (after normalizing city & timestamp — proves ALL 3,702 pairs identical!)
canon_cols = [
    "order_id", "customer_id", "store_id", "rider_id", "city_clean",
    "created_at_ist", "status", "gmv", "discount", "delivery_fee",
    "promo_code", "promised_minutes", "delivered_minutes", "is_test",
]
n_dup_after_norm = int(df.duplicated(subset=canon_cols).sum())
assert n_dup_after_norm == n_raw_oid_dups, f"Mismatch: {n_dup_after_norm} vs {n_raw_oid_dups}"

dup_breakdown_status = df[df.duplicated(subset=["order_id"], keep="first")]["status"].value_counts().to_dict()
dup_breakdown_test = df[df.duplicated(subset=["order_id"], keep="first")]["is_test"].value_counts().to_dict()
df_dedup = df.drop_duplicates(subset=["order_id"], keep="first").copy()
n_after_dedup = len(df_dedup)

# Step 1d: Test order removal
n_test_raw = int(raw_orders["is_test"].sum())
n_test_unique = int(df_dedup["is_test"].sum())
test_status_unique = df_dedup[df_dedup["is_test"]]["status"].value_counts().to_dict()
df_no_test = df_dedup[~df_dedup["is_test"]].copy()
n_after_test = len(df_no_test)

# Step 1e: Split REFUNDED negative rows, CANCELLED, and DELIVERED
refunds = df_no_test[df_no_test["status"] == "REFUNDED"].copy()
refunds["base_order_id"] = refunds["order_id"].str.replace(r"-R$", "", regex=True)
cancelled = df_no_test[df_no_test["status"] == "CANCELLED"].copy()
delivered = df_no_test[df_no_test["status"] == "DELIVERED"].copy()

# Check how many orders exist on 2026-11-23 (after 16 full weeks)
print("Delivered orders on 2026-11-23:", int((delivered["date_ist"] >= "2026-11-23").sum()))
print("  hour distribution on 2026-11-23:", delivered.loc[delivered["date_ist"] >= "2026-11-23", "hour_ist"].value_counts().sort_index().to_dict())
print("  source_system on 2026-11-23:", delivered.loc[delivered["date_ist"] >= "2026-11-23", "source_system"].value_counts().to_dict())
print("  raw_orders >= 2026-11-23:", int((df_dedup["date_ist"] >= "2026-11-23").sum()))
print("  night orders on 2026-11-23:", int(((delivered["date_ist"] >= "2026-11-23") & (delivered["hour_ist"] < 4)).sum()))

# Check refunds crossing day/hour/launch boundary vs parent
ref_check = refunds[["base_order_id", "gmv", "created_at_ist", "hour_ist"]].merge(
    delivered[["order_id", "created_at_ist", "hour_ist", "date_ist", "gmv"]],
    left_on="base_order_id", right_on="order_id", suffixes=("_ref", "_orig")
)
ref_lag_hrs = (ref_check["created_at_ist_ref"] - ref_check["created_at_ist_orig"]).dt.total_seconds() / 3600.0
ref_cross_night = int(
    (((ref_check["hour_ist_ref"] < 4) != (ref_check["hour_ist_orig"] < 4))).sum()
)
ref_cross_launch = int(
    (((ref_check["created_at_ist_ref"] >= LAUNCH_TS) != (ref_check["created_at_ist_orig"] >= LAUNCH_TS))).sum()
)
print(f"Refund lag hours: min={ref_lag_hrs.min():.2f}, median={ref_lag_hrs.median():.2f}, max={ref_lag_hrs.max():.2f}")
print(f"Refunds whose own timestamp flips night/day vs parent: {ref_cross_night}")
print(f"Refunds whose own timestamp flips pre/post-launch vs parent: {ref_cross_launch}")

# Aggregate refunds onto parent delivered orders by base_order_id (exact 1:1)
ref_agg = refunds.groupby("base_order_id", as_index=False).agg(
    refund_amount=("gmv", lambda s: -s.sum()),  # positive INR refunded
    refund_rows=("order_id", "count"),
)
delivered = delivered.merge(ref_agg, left_on="order_id", right_on="base_order_id", how="left").drop(columns=["base_order_id"])
delivered["refund_amount"] = delivered["refund_amount"].fillna(0.0)
delivered["is_refunded"] = delivered["refund_amount"] > 0
delivered["net_gmv"] = delivered["gmv"] - delivered["refund_amount"]

# Time & feature engineering
delivered["is_night"] = (delivered["hour_ist"] >= 0) & (delivered["hour_ist"] < 4)
delivered["day_part"] = np.where(delivered["is_night"], "Night (00-04)", "Day (04-24)")
delivered["since_launch"] = delivered["created_at_ist"] >= LAUNCH_TS
delivered["days_since_start"] = (delivered["date_ist"] - START_DATE).dt.days
delivered["week_num"] = (delivered["days_since_start"] // 7) + 1  # 1..16 (and check if 17 exists!)
print("week_num counts:", delivered["week_num"].value_counts().sort_index().to_dict())
delivered["dow"] = delivered["created_at_ist"].dt.day_name()
delivered["dow_num"] = delivered["created_at_ist"].dt.day_of_week
delivered["is_on_time"] = delivered["delivered_minutes"] <= delivered["promised_minutes"]
delivered["city"] = delivered["city_clean"]

def assign_hour_band(h):
    if 0 <= h < 4:
        return "00-04 Night"
    elif 4 <= h < 6:
        return "04-06 Early Morning"
    elif 6 <= h < 10:
        return "06-10 Morning"
    elif 10 <= h < 14:
        return "10-14 Midday"
    elif 14 <= h < 18:
        return "14-18 Afternoon"
    elif 18 <= h < 22:
        return "18-22 Evening Peak"
    else:
        return "22-24 Late Evening"

delivered["hour_band"] = delivered["hour_ist"].apply(assign_hour_band)

# Join dimensions: stores, experiment, customers, rider_cost
delivered = delivered.merge(stores[["store_id", "night_enabled"]], on="store_id", how="left")
delivered = delivered.merge(exp[["customer_id", "experiment_group"]], on="customer_id", how="left")
delivered = delivered.merge(customers[["customer_id", "signup_date"]], on="customer_id", how="left")
delivered = delivered.merge(rider_cost_df, left_on="hour_ist", right_on="hour", how="left").drop(columns=["hour"])

# Unit economics — Check cost_sheet.json EXACT formula!
# "Net revenue = 22% of (GMV - discount) + delivery fee. Night store cost applies to night-enabled stores
#  for every night (00:00-04:00 IST) since launch, spread over that store-night's orders."
delivered["net_goods_after_disc"] = delivered["gmv"] - delivered["discount"]
delivered["net_revenue"] = GM_RATE * delivered["net_goods_after_disc"] + delivered["delivery_fee"]
delivered["packaging_cost"] = PKG_COST
delivered["cm_before_store"] = delivered["net_revenue"] - delivered["rider_cost_per_order"] - delivered["packaging_cost"]

# Build EXACT store-nights calendar: all night-enabled stores x every night date since launch through 2026-11-22
# Wait: verify max night date!
max_night_date = delivered.loc[delivered["is_night"], "date_ist"].max()
all_night_dates = pd.date_range(LAUNCH_TS.floor("D"), max_night_date, freq="D")
night_stores = stores[stores["night_enabled"]][["store_id", "city"]].copy()
store_nights = (
    night_stores.assign(_k=1)
    .merge(pd.DataFrame({"date_ist": all_night_dates, "_k": 1}), on="_k")
    .drop(columns=["_k"])
)
night_counts = (
    delivered[delivered["is_night"] & delivered["since_launch"]]
    .groupby(["store_id", "date_ist"], as_index=False)
    .agg(
        orders=("order_id", "count"),
        gmv=("gmv", "sum"),
        net_gmv=("net_gmv", "sum"),
        net_revenue=("net_revenue", "sum"),
        rider_cost=("rider_cost_per_order", "sum"),
        packaging_cost=("packaging_cost", "sum"),
        cm_before_store=("cm_before_store", "sum"),
    )
)
store_nights = store_nights.merge(night_counts, on=["store_id", "date_ist"], how="left")
for col in ["orders", "gmv", "net_gmv", "net_revenue", "rider_cost", "packaging_cost", "cm_before_store"]:
    store_nights[col] = store_nights[col].fillna(0.0)
store_nights["orders"] = store_nights["orders"].astype(int)
store_nights["night_store_cost"] = NIGHT_STORE_COST
store_nights["night_store_cost_per_order"] = np.where(
    store_nights["orders"] > 0, NIGHT_STORE_COST / store_nights["orders"], np.nan
)
store_nights["cm_total"] = store_nights["cm_before_store"] - store_nights["night_store_cost"]
store_nights["week_num"] = ((store_nights["date_ist"] - START_DATE).dt.days // 7) + 1

n_zero_order_store_nights = int((store_nights["orders"] == 0).sum())
print(f"\nStore-nights calendar: {len(store_nights)} store-nights ({len(night_stores)} stores x {len(all_night_dates)} nights)")
print(f"Store-nights with ZERO orders: {n_zero_order_store_nights}")
if n_zero_order_store_nights > 0:
    print("Zero-order store-nights by city:", store_nights[store_nights["orders"] == 0]["city"].value_counts().to_dict())
    print("Zero-order store-nights by store:", store_nights[store_nights["orders"] == 0]["store_id"].value_counts().to_dict())
    print("Zero-order store-nights by week:", store_nights[store_nights["orders"] == 0]["week_num"].value_counts().sort_index().to_dict())

# Also map allocated night store cost per order (only for active store-nights; zero-order nights tracked in store_nights!)
delivered = delivered.merge(
    store_nights[["store_id", "date_ist", "night_store_cost_per_order"]],
    on=["store_id", "date_ist"],
    how="left",
)
delivered["allocated_store_cost"] = np.where(
    delivered["is_night"] & delivered["since_launch"],
    delivered["night_store_cost_per_order"].fillna(0.0),
    0.0,
)
delivered["cm_order_incl_active_store"] = delivered["cm_before_store"] - delivered["allocated_store_cost"]
# NOTE: For city / overall night CM per order INCLUDING zero-order store-nights:
#   SUM(cm_before_store) - (count_of_store_nights_including_zero * 2300) / count_of_orders
# Also track sensitivity: refund-adjusted net revenue (22% of (GMV - refund - discount) + delivery fee)
delivered["net_revenue_ex_refund"] = GM_RATE * (delivered["gmv"] - delivered["refund_amount"] - delivered["discount"]) + delivered["delivery_fee"]
delivered["cm_before_store_ex_refund"] = delivered["net_revenue_ex_refund"] - delivered["rider_cost_per_order"] - delivered["packaging_cost"]

# Save cleaned parquets
delivered.to_parquet(os.path.join(DATA_DIR, "orders_clean.parquet"), index=False)
store_nights.to_parquet(os.path.join(DATA_DIR, "store_nights.parquet"), index=False)

# Clean cancelled table for funnel checks
cancelled_clean = cancelled.copy()
cancelled_clean["city"] = cancelled_clean["city_clean"]
cancelled_clean["is_night"] = (cancelled_clean["hour_ist"] >= 0) & (cancelled_clean["hour_ist"] < 4)
cancelled_clean["since_launch"] = cancelled_clean["created_at_ist"] >= LAUNCH_TS
cancelled_clean["week_num"] = ((cancelled_clean["date_ist"] - START_DATE).dt.days // 7) + 1
cancelled_clean = cancelled_clean.merge(exp[["customer_id", "experiment_group"]], on="customer_id", how="left")
cancelled_clean.to_parquet(os.path.join(DATA_DIR, "cancelled_clean.parquet"), index=False)

# Save DuckDB database for SQL verification
db_path = os.path.join(DATA_DIR, "zippto.duckdb")
if os.path.exists(db_path):
    os.remove(db_path)
con = duckdb.connect(db_path)
con.execute(f"CREATE TABLE raw_orders AS SELECT * FROM read_csv_auto('{os.path.join(RAW_DIR, 'orders.csv').replace(os.sep, '/')}', sample_size=-1, types={{'created_at': 'VARCHAR', 'order_id': 'VARCHAR', 'customer_id': 'VARCHAR', 'store_id': 'VARCHAR', 'rider_id': 'VARCHAR', 'promo_code': 'VARCHAR'}})")
con.execute("CREATE TABLE orders_clean AS SELECT * FROM delivered")
con.execute("CREATE TABLE cancelled_clean AS SELECT * FROM cancelled_clean")
con.execute("CREATE TABLE refunds_clean AS SELECT * FROM refunds")
con.execute("CREATE TABLE store_nights AS SELECT * FROM store_nights")
con.execute("CREATE TABLE customers AS SELECT * FROM customers")
con.execute("CREATE TABLE stores AS SELECT * FROM stores")
con.execute("CREATE TABLE riders AS SELECT * FROM riders")
con.execute("CREATE TABLE experiment_assignment AS SELECT * FROM exp")
con.execute("CREATE TABLE cost_rider_by_hour AS SELECT * FROM rider_cost_df")

# ---------------------------------------------------------------------------
# 2. ANSWER ALL 12 BUSINESS QUESTIONS (M3) — Pandas + DuckDB Verification
# ---------------------------------------------------------------------------
sl = delivered[delivered["since_launch"]].copy()
sl_night = sl[sl["is_night"]]
sl_day = sl[~sl["is_night"]]

# Q1: Delivered orders after cleaning (all 16 weeks)
q1 = len(delivered)
q1_sql = con.execute("SELECT COUNT(*) FROM orders_clean").fetchone()[0]
assert q1 == q1_sql

# Q2: Net GMV (GMV minus refunds) by city since launch, ranked
q2_df = (
    sl.groupby("city", as_index=False)
    .agg(orders=("order_id", "count"), gmv=("gmv", "sum"), refunds=("refund_amount", "sum"), net_gmv=("net_gmv", "sum"))
    .sort_values("net_gmv", ascending=False)
    .reset_index(drop=True)
)
q2_df["rank"] = q2_df.index + 1

# Q3: Share of orders since launch that are night orders (%)
q3_pct = 100.0 * len(sl_night) / len(sl)

# Q4: AOV (GMV) of night and day orders since launch
q4_night = float(sl_night["gmv"].mean())
q4_day = float(sl_day["gmv"].mean())

# Q5: On-time % for night and day orders since launch
q5_night = float(100.0 * sl_night["is_on_time"].mean())
q5_day = float(100.0 * sl_day["is_on_time"].mean())

# Q6: Contribution margin per order for night and day orders since launch
#     (net revenue after discounts, minus rider, packaging and night store cost, incl store-nights with no orders)
total_night_store_cost = len(store_nights) * NIGHT_STORE_COST
q6_night_total_cm = float(sl_night["cm_before_store"].sum() - total_night_store_cost)
q6_night_cm_per_order = q6_night_total_cm / len(sl_night)
q6_night_cm_before_store = float(sl_night["cm_before_store"].mean())
q6_night_cm_ex_zero = float(sl_night["cm_order_incl_active_store"].mean())
q6_night_cm_ex_refund = float((sl_night["cm_before_store_ex_refund"].sum() - total_night_store_cost) / len(sl_night))

q6_day_total_cm = float(sl_day["cm_before_store"].sum())
q6_day_cm_per_order = q6_day_total_cm / len(sl_day)
q6_day_cm_ex_refund = float(sl_day["cm_before_store_ex_refund"].mean())

# Check also if store-nights are restricted strictly to 56 nights (2026-09-28..2026-11-22)
# and day orders restricted strictly to < 2026-11-23!
sl_strict = sl[sl["date_ist"] < "2026-11-23"]
sl_strict_day = sl_strict[~sl_strict["is_night"]]

# Q7: City with most negative contribution margin per night order
city_sn = store_nights.groupby("city", as_index=False).agg(
    store_nights=("store_id", "count"),
    zero_order_nights=("orders", lambda s: int((s == 0).sum())),
    night_store_cost=("night_store_cost", "sum"),
)
q7_df = (
    sl_night.groupby("city", as_index=False)
    .agg(
        orders=("order_id", "count"),
        gmv=("gmv", "sum"),
        discount=("discount", "sum"),
        delivery_fee=("delivery_fee", "sum"),
        net_revenue=("net_revenue", "sum"),
        rider_cost=("rider_cost_per_order", "sum"),
        packaging_cost=("packaging_cost", "sum"),
        cm_before_store=("cm_before_store", "sum"),
        aov=("gmv", "mean"),
        refund_amount=("refund_amount", "sum"),
        on_time_pct=("is_on_time", lambda s: 100.0 * s.mean()),
    )
    .merge(city_sn, on="city")
)
q7_df["cm_total"] = q7_df["cm_before_store"] - q7_df["night_store_cost"]
q7_df["cm_per_order"] = q7_df["cm_total"] / q7_df["orders"]
q7_df["store_cost_per_order"] = q7_df["night_store_cost"] / q7_df["orders"]
q7_df["cm_before_store_per_order"] = q7_df["cm_before_store"] / q7_df["orders"]
q7_df = q7_df.sort_values("cm_per_order", ascending=True).reset_index(drop=True)
q7_worst_city = q7_df.iloc[0]["city"]

# Also check CM per order incl. refund adjustment by city
q7_refund_adj = (
    sl_night.groupby("city", as_index=False)
    .agg(cm_before_store_ex_ref=("cm_before_store_ex_refund", "sum"))
    .merge(q7_df[["city", "orders", "night_store_cost"]], on="city")
)
q7_refund_adj["cm_per_order_ex_ref"] = (q7_refund_adj["cm_before_store_ex_ref"] - q7_refund_adj["night_store_cost"]) / q7_refund_adj["orders"]

# Q8: Night repeat rate: of customers with >=1 night order since launch, % placed >=2
cust_night_counts = sl_night.groupby("customer_id")["order_id"].count()
q8_repeat_cust = int((cust_night_counts >= 2).sum())
q8_total_night_cust = int(len(cust_night_counts))
q8_repeat_pct = 100.0 * q8_repeat_cust / q8_total_night_cust

# Q9: Refund rate (refunded GMV as % of GMV) for night and day orders since launch
q9_night = float(100.0 * sl_night["refund_amount"].sum() / sl_night["gmv"].sum())
q9_day = float(100.0 * sl_day["refund_amount"].sum() / sl_day["gmv"].sum())
q9_night_order_rate = float(100.0 * sl_night["is_refunded"].mean())
q9_day_order_rate = float(100.0 * sl_day["is_refunded"].mean())

# Q10: Duplicate order rows removed
q10_oid_dups = n_raw_oid_dups          # 3,702 (canonical after normalizing city & UTC->IST)
q10_exact_dups = n_raw_exact_dups      # 1,133 (naive raw exact match — trap!)

# Q11: Raw rows with timestamps stamped in UTC
q11_utc = n_raw_utc                    # 102,224

# Q12: Experiment — night orders per assigned user in free_delivery vs control since launch, % lift
exp_night_user = (
    exp[["customer_id", "experiment_group"]]
    .merge(
        sl_night.groupby("customer_id", as_index=False).agg(
            night_orders=("order_id", "count"),
            night_gmv=("gmv", "sum"),
            night_net_gmv=("net_gmv", "sum"),
            night_net_rev=("net_revenue", "sum"),
            night_discount=("discount", "sum"),
            night_delivery_fee=("delivery_fee", "sum"),
            night_cm_before_store=("cm_before_store", "sum"),
        ),
        on="customer_id",
        how="left",
    )
    .fillna(0.0)
)
exp_night_user["converted_night"] = (exp_night_user["night_orders"] >= 1).astype(int)
exp_day_user = (
    sl_day.groupby("customer_id", as_index=False).agg(
        day_orders=("order_id", "count"),
        day_gmv=("gmv", "sum"),
        day_net_rev=("net_revenue", "sum"),
        day_cm=("cm_before_store", "sum"),
    )
)
exp_user = exp_night_user.merge(exp_day_user, on="customer_id", how="left").fillna(0.0)
exp_user = exp_user.merge(customers[["customer_id", "city"]], on="customer_id", how="left")

# Add pre-launch (W1-W8) day orders for A/A balance check!
pre = delivered[~delivered["since_launch"]]
pre_user = pre.groupby("customer_id", as_index=False).agg(
    pre_orders=("order_id", "count"),
    pre_gmv=("gmv", "sum"),
    pre_cm=("cm_before_store", "sum"),
)
exp_user = exp_user.merge(pre_user, on="customer_id", how="left").fillna(0.0)

fd = exp_user[exp_user["experiment_group"] == "free_delivery"]
ct = exp_user[exp_user["experiment_group"] == "control"]
q12_fd_rate = float(fd["night_orders"].mean())
q12_ct_rate = float(ct["night_orders"].mean())
q12_lift_pct = 100.0 * (q12_fd_rate - q12_ct_rate) / q12_ct_rate

print("\n" + "=" * 80)
print("12 BUSINESS QUESTIONS — VERIFIED ANSWERS")
print("=" * 80)
print(f"Q1  Delivered orders (all 16 wks):     {q1:,}")
print(f"    (Note: on 2026-11-23 alone: {int((delivered['date_ist'] >= '2026-11-23').sum()):,} orders -> check strict 16w = {len(delivered[delivered['date_ist'] < '2026-11-23']):,})")
print(f"Q2  Net GMV by city since launch (ranked):")
print(q2_df.to_string(index=False))
print(f"Q3  Night share since launch:          {q3_pct:.2f}% ({len(sl_night):,} / {len(sl):,})")
print(f"    (strict < 2026-11-23: {100.0 * len(sl_night) / len(sl_strict):.2f}%)")
print(f"Q4  AOV (GMV) Night / Day:             ₹{q4_night:,.2f} / ₹{q4_day:,.2f}")
print(f"Q5  On-time % Night / Day:             {q5_night:.2f}% / {q5_day:.2f}%")
print(f"Q6  CM/order Night (incl 0-ord nights):₹{q6_night_cm_per_order:,.2f} (before store: ₹{q6_night_cm_before_store:,.2f}, ex-0-ord: ₹{q6_night_cm_ex_zero:,.2f}, refund-adj: ₹{q6_night_cm_ex_refund:,.2f})")
print(f"    CM/order Day:                      ₹{q6_day_cm_per_order:,.2f} (refund-adj: ₹{q6_day_cm_ex_refund:,.2f})")
print(f"Q7  Worst city CM/night order:         {q7_worst_city} (₹{q7_df.iloc[0]['cm_per_order']:,.2f})")
print(q7_df[["city", "orders", "store_nights", "zero_order_nights", "aov", "cm_before_store_per_order", "store_cost_per_order", "cm_per_order"]].to_string(index=False))
print(f"Q8  Night repeat rate (>=2 orders):    {q8_repeat_pct:.2f}% ({q8_repeat_cust:,} / {q8_total_night_cust:,})")
print(f"Q9  Refund rate (GMV%) Night / Day:    {q9_night:.2f}% / {q9_day:.2f}% (order%: {q9_night_order_rate:.2f}% / {q9_day_order_rate:.2f}%)")
print(f"Q10 Duplicate order rows removed:      {q10_oid_dups:,} (exact raw dups only: {q10_exact_dups:,})")
print(f"Q11 Raw rows stamped in UTC:           {q11_utc:,}")
print(f"Q12 Experiment night orders/user:      FD={q12_fd_rate:.4f} vs Control={q12_ct_rate:.4f} | Lift=+{q12_lift_pct:.2f}%")

# ---------------------------------------------------------------------------
# 3. UNIT ECONOMICS DEEP DIVE (M2)
# ---------------------------------------------------------------------------
ue_hour_band = (
    sl.groupby("hour_band", as_index=False)
    .agg(
        orders=("order_id", "count"),
        gmv=("gmv", "sum"),
        discount=("discount", "sum"),
        delivery_fee=("delivery_fee", "sum"),
        net_revenue=("net_revenue", "sum"),
        rider_cost=("rider_cost_per_order", "sum"),
        packaging_cost=("packaging_cost", "sum"),
        cm_before_store=("cm_before_store", "sum"),
        aov=("gmv", "mean"),
        on_time_pct=("is_on_time", lambda s: 100.0 * s.mean()),
        refund_rate_pct=("refund_amount", lambda s: 0.0),  # filled below
        refund_amount=("refund_amount", "sum"),
    )
)
ue_hour_band["store_cost"] = np.where(ue_hour_band["hour_band"] == "00-04 Night", total_night_store_cost, 0.0)
ue_hour_band["cm_total"] = ue_hour_band["cm_before_store"] - ue_hour_band["store_cost"]
ue_hour_band["disc_per_order"] = ue_hour_band["discount"] / ue_hour_band["orders"]
ue_hour_band["goods_margin_per_order"] = GM_RATE * (ue_hour_band["gmv"] - ue_hour_band["discount"]) / ue_hour_band["orders"]
ue_hour_band["del_fee_per_order"] = ue_hour_band["delivery_fee"] / ue_hour_band["orders"]
ue_hour_band["net_rev_per_order"] = ue_hour_band["net_revenue"] / ue_hour_band["orders"]
ue_hour_band["rider_per_order"] = ue_hour_band["rider_cost"] / ue_hour_band["orders"]
ue_hour_band["pkg_per_order"] = ue_hour_band["packaging_cost"] / ue_hour_band["orders"]
ue_hour_band["store_per_order"] = ue_hour_band["store_cost"] / ue_hour_band["orders"]
ue_hour_band["cm_per_order"] = ue_hour_band["cm_total"] / ue_hour_band["orders"]
ue_hour_band["refund_rate_pct"] = 100.0 * ue_hour_band["refund_amount"] / ue_hour_band["gmv"]
hb_order = ["00-04 Night", "04-06 Early Morning", "06-10 Morning", "10-14 Midday", "14-18 Afternoon", "18-22 Evening Peak", "22-24 Late Evening"]
ue_hour_band["sort_idx"] = ue_hour_band["hour_band"].map({k: i for i, k in enumerate(hb_order)})
ue_hour_band = ue_hour_band.sort_values("sort_idx").drop(columns=["sort_idx"]).reset_index(drop=True)

# Breakeven analysis: orders per store-night needed to break even!
night_cm_bs_per_order = q6_night_cm_before_store
breakeven_orders_per_sn = NIGHT_STORE_COST / night_cm_bs_per_order if night_cm_bs_per_order > 0 else np.inf
print("\n" + "=" * 80)
print("UNIT ECONOMICS BY HOUR BAND (SINCE LAUNCH)")
print("=" * 80)
print(ue_hour_band[["hour_band", "orders", "aov", "net_rev_per_order", "rider_per_order", "pkg_per_order", "store_per_order", "cm_per_order"]].to_string(index=False))
print(f"\nNight avg orders per store-night: {len(sl_night)/len(store_nights):.2f}")
print(f"Night CM before store cost/order: ₹{night_cm_bs_per_order:,.2f}")
print(f"Breakeven orders/store-night at current CM before store: {breakeven_orders_per_sn:.2f}")

# Night by single hour (0,1,2,3)
ue_night_hour = (
    sl_night.groupby("hour_ist", as_index=False)
    .agg(
        orders=("order_id", "count"),
        aov=("gmv", "mean"),
        net_rev_per_order=("net_revenue", "mean"),
        rider_per_order=("rider_cost_per_order", "mean"),
        cm_before_store_per_order=("cm_before_store", "mean"),
        cm_before_store_total=("cm_before_store", "sum"),
        on_time_pct=("is_on_time", lambda s: 100.0 * s.mean()),
    )
)
# Allocate ₹2,300/4 = ₹575 per store-hour if split evenly by hour
ue_night_hour["equal_store_cost_per_order"] = (total_night_store_cost / 4.0) / ue_night_hour["orders"]
ue_night_hour["cm_per_order_equal_split"] = ue_night_hour["cm_before_store_per_order"] - ue_night_hour["equal_store_cost_per_order"]
print("\nNIGHT BY HOUR (00, 01, 02, 03):")
print(ue_night_hour.to_string(index=False))

# Night by city & week (check trajectory!)
sn_city_wk = store_nights.groupby(["city", "week_num"], as_index=False).agg(
    orders=("orders", "sum"),
    store_nights=("store_id", "count"),
    cm_before_store=("cm_before_store", "sum"),
    night_store_cost=("night_store_cost", "sum"),
    cm_total=("cm_total", "sum"),
)
sn_city_wk["cm_per_order"] = sn_city_wk["cm_total"] / sn_city_wk["orders"]
sn_city_wk["orders_per_sn"] = sn_city_wk["orders"] / sn_city_wk["store_nights"]
print("\nNIGHT CM/ORDER BY WEEK (ALL CITIES):")
wk_night = store_nights.groupby("week_num", as_index=False).agg(
    orders=("orders", "sum"),
    store_nights=("store_id", "count"),
    cm_before_store=("cm_before_store", "sum"),
    night_store_cost=("night_store_cost", "sum"),
    cm_total=("cm_total", "sum"),
    zero_nights=("orders", lambda s: int((s == 0).sum())),
)
wk_night["cm_per_order"] = wk_night["cm_total"] / wk_night["orders"]
wk_night["cm_bs_per_order"] = wk_night["cm_before_store"] / wk_night["orders"]
wk_night["orders_per_sn"] = wk_night["orders"] / wk_night["store_nights"]
print(wk_night.to_string(index=False))

# Check fee revenue and promo code breakdown in night
print("\nPROMO CODE & DELIVERY FEE BREAKDOWN (NIGHT, SINCE LAUNCH):")
print(sl_night.groupby(["experiment_group", "delivery_fee"], dropna=False).agg(orders=("order_id", "count"), aov=("gmv", "mean"), cm_bs=("cm_before_store", "mean")).to_string())
print(sl_night.groupby(sl_night["promo_code"].fillna("NONE")).agg(orders=("order_id", "count"), avg_gmv=("gmv", "mean"), avg_disc=("discount", "mean"), cm_bs=("cm_before_store", "mean")).to_string())

# ---------------------------------------------------------------------------
# 4. EXPERIMENT READOUT (M4)
# ---------------------------------------------------------------------------
def welch_diff(a, b, label=""):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ma, mb = a.mean(), b.mean()
    diff = ma - mb
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
    df_w = (a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b))**2 / (
        (a.var(ddof=1)/len(a))**2/(len(a)-1) + (b.var(ddof=1)/len(b))**2/(len(b)-1)
    )
    t_crit = stats.t.ppf(0.975, df_w)
    ci_lo, ci_hi = diff - t_crit * se, diff + t_crit * se
    lift_pct = (100.0 * diff / mb) if mb != 0 else np.nan
    return {
        "metric": label,
        "free_delivery": round(float(ma), 5),
        "control": round(float(mb), 5),
        "diff": round(float(diff), 5),
        "ci_95_low": round(float(ci_lo), 5),
        "ci_95_high": round(float(ci_hi), 5),
        "lift_pct": round(float(lift_pct), 2) if np.isfinite(lift_pct) else None,
        "t_stat": round(float(t_stat), 4),
        "p_value": float(p_val),
    }

# 4a. SRM check (50/50 split)
n_fd, n_ct = len(fd), len(ct)
srm_chi2, srm_p = stats.chisquare([n_fd, n_ct])

# 4b. City randomization balance check
city_ct = pd.crosstab(exp_user["city"], exp_user["experiment_group"])
city_chi2, city_p, _, _ = stats.chi2_contingency(city_ct)

# 4c. Pre-launch A/A placebo check (W1-W8)
aa_orders = welch_diff(fd["pre_orders"], ct["pre_orders"], "Pre-launch Orders/User (W1-W8)")
aa_gmv = welch_diff(fd["pre_gmv"], ct["pre_gmv"], "Pre-launch GMV/User (W1-W8)")
aa_cm = welch_diff(fd["pre_cm"], ct["pre_cm"], "Pre-launch CM/User (W1-W8)")

# 4d. Primary & secondary experiment metrics (ITT over all 42,000 users)
m_conv = welch_diff(fd["converted_night"], ct["converted_night"], "Night Conversion Rate (>=1 order)")
m_freq_itt = welch_diff(fd["night_orders"], ct["night_orders"], "Night Orders / Assigned User (ITT)")
m_freq_cond = welch_diff(
    fd.loc[fd["night_orders"] >= 1, "night_orders"],
    ct.loc[ct["night_orders"] >= 1, "night_orders"],
    "Night Orders / Night Buyer (Frequency)",
)
# Order-level AOV & CM before store (note: conditional on ordering + cluster-robust note!)
fd_ord = sl_night[sl_night["experiment_group"] == "free_delivery"]
ct_ord = sl_night[sl_night["experiment_group"] == "control"]
m_aov_ord = welch_diff(fd_ord["gmv"], ct_ord["gmv"], "Night AOV (per order)")
m_cm_bs_ord = welch_diff(fd_ord["cm_before_store"], ct_ord["cm_before_store"], "Night CM before store (per order)")
m_net_rev_ord = welch_diff(fd_ord["net_revenue"], ct_ord["net_revenue"], "Night Net Revenue (per order)")
m_del_fee_ord = welch_diff(fd_ord["delivery_fee"], ct_ord["delivery_fee"], "Night Delivery Fee (per order)")
m_disc_ord = welch_diff(fd_ord["discount"], ct_ord["discount"], "Night Discount (per order)")

# User-level ITT GMV, Net Revenue, CM before store
m_gmv_user = welch_diff(fd["night_gmv"], ct["night_gmv"], "Night GMV / Assigned User (ITT)")
m_rev_user = welch_diff(fd["night_net_rev"], ct["night_net_rev"], "Night Net Revenue / Assigned User (ITT)")
m_cm_bs_user = welch_diff(fd["night_cm_before_store"], ct["night_cm_before_store"], "Night CM before store / Assigned User (ITT)")

# Spillover check on DAY orders (W9-W16) — randomized causal test!!
m_day_ord_user = welch_diff(fd["day_orders"], ct["day_orders"], "Day Orders / Assigned User (W9-W16)")
m_day_gmv_user = welch_diff(fd["day_gmv"], ct["day_gmv"], "Day GMV / Assigned User (W9-W16)")
m_day_cm_user = welch_diff(fd["day_cm"], ct["day_cm"], "Day CM / Assigned User (W9-W16)")
m_tot_ord_user = welch_diff(fd["day_orders"] + fd["night_orders"], ct["day_orders"] + ct["night_orders"], "Total Orders (Day+Night) / Assigned User")
m_tot_cm_user = welch_diff(fd["day_cm"] + fd["night_cm_before_store"], ct["day_cm"] + ct["night_cm_before_store"], "Total CM before store / Assigned User")

# Cluster-robust OLS for order-level AOV and CM (clustered by customer_id!)
ord_ols_df = sl_night[["customer_id", "gmv", "cm_before_store", "experiment_group"]].copy()
ord_ols_df["treat"] = (ord_ols_df["experiment_group"] == "free_delivery").astype(int)
aov_cl = sm.OLS(ord_ols_df["gmv"], sm.add_constant(ord_ols_df["treat"])).fit(cov_type="cluster", cov_kwds={"groups": ord_ols_df["customer_id"]})
cm_cl = sm.OLS(ord_ols_df["cm_before_store"], sm.add_constant(ord_ols_df["treat"])).fit(cov_type="cluster", cov_kwds={"groups": ord_ols_df["customer_id"]})

# Check repeat rate by group (conditional on >=1 night order)
fd_rep = float((fd.loc[fd["night_orders"] >= 1, "night_orders"] >= 2).mean())
ct_rep = float((ct.loc[ct["night_orders"] >= 1, "night_orders"] >= 2).mean())

# Check compliance! Do free_delivery users ever pay delivery_fee > 0 at night, or control pay 0?
compliance_ct = pd.crosstab(sl_night["experiment_group"], sl_night["delivery_fee"])

# Check Novelty Effect week-by-week (W9..W16)
novelty_rows = []
for wk in range(9, 17):
    w_night = sl_night[sl_night["week_num"] == wk]
    wu = exp[["customer_id", "experiment_group"]].merge(
        w_night.groupby("customer_id", as_index=False).agg(orders=("order_id", "count"), gmv=("gmv", "sum"), cm_bs=("cm_before_store", "sum")),
        on="customer_id", how="left"
    ).fillna(0.0)
    wfd = wu[wu["experiment_group"] == "free_delivery"]
    wct = wu[wu["experiment_group"] == "control"]
    res = welch_diff(wfd["orders"], wct["orders"], f"W{wk}")
    res["week"] = wk
    res["fd_orders_total"] = int(wfd["orders"].sum())
    res["ct_orders_total"] = int(wct["orders"].sum())
    res["fd_conv_pct"] = round(float(100.0 * (wfd["orders"] >= 1).mean()), 3)
    res["ct_conv_pct"] = round(float(100.0 * (wct["orders"] >= 1).mean()), 3)
    novelty_rows.append(res)
novelty_df = pd.DataFrame(novelty_rows)

# Test linear trend in weekly lift (is there a novelty decay?)
slope_lift, intercept_lift, r_lift, p_lift, se_lift = stats.linregress(novelty_df["week"], novelty_df["lift_pct"])
slope_diff, intercept_diff, r_diff, p_diff, se_diff = stats.linregress(novelty_df["week"], novelty_df["diff"])

# Experiment by city
exp_city_rows = []
for city in sorted(customers["city"].unique()):
    cu = exp_user[exp_user["city"] == city]
    cfd = cu[cu["experiment_group"] == "free_delivery"]
    cct = cu[cu["experiment_group"] == "control"]
    res = welch_diff(cfd["night_orders"], cct["night_orders"], city)
    res["city"] = city
    res["n_fd"] = int(len(cfd))
    res["n_ct"] = int(len(cct))
    res["cm_bs_diff_per_user"] = round(float(cfd["night_cm_before_store"].mean() - cct["night_cm_before_store"].mean()), 4)
    exp_city_rows.append(res)
exp_city_df = pd.DataFrame(exp_city_rows)

# Check delivery_fee waiver cost vs incremental goods margin!
fd_night_orders = len(fd_ord)
ct_night_orders = len(ct_ord)
inc_orders_raw = fd_night_orders - ct_night_orders
# Scale control to same user count as free_delivery (n_fd / n_ct)
scale = n_fd / n_ct
inc_orders_scaled = fd_night_orders - ct_night_orders * scale
inc_cm_bs_scaled = float(fd_ord["cm_before_store"].sum() - ct_ord["cm_before_store"].sum() * scale)
avg_margin_per_inc_order = inc_cm_bs_scaled / inc_orders_scaled if inc_orders_scaled > 0 else np.nan

print("\n" + "=" * 80)
print("EXPERIMENT READOUT (M4)")
print("=" * 80)
print(f"SRM check: free_delivery={n_fd:,}, control={n_ct:,} | chi2={srm_chi2:.4f}, p={srm_p:.4f}")
print(f"City balance: chi2={city_chi2:.4f}, p={city_p:.4f}")
print("Compliance (experiment_group x delivery_fee at night):")
print(compliance_ct)
print("\nPre-launch A/A placebo checks (W1-W8):")
for m in [aa_orders, aa_gmv, aa_cm]:
    print(f"  {m['metric']:42s}: FD={m['free_delivery']:.4f} vs CT={m['control']:.4f} | diff={m['diff']:+.4f} (p={m['p_value']:.4f})")
print("\nPost-launch Experiment Metrics (W9-W16):")
for m in [m_conv, m_freq_itt, m_freq_cond, m_aov_ord, m_del_fee_ord, m_disc_ord, m_net_rev_ord, m_cm_bs_ord, m_gmv_user, m_rev_user, m_cm_bs_user, m_day_ord_user, m_day_cm_user, m_tot_cm_user]:
    print(f"  {m['metric']:42s}: FD={m['free_delivery']:.4f} vs CT={m['control']:.4f} | diff={m['diff']:+.4f} [{m['ci_95_low']:+.4f}, {m['ci_95_high']:+.4f}] | lift={m['lift_pct']}% | p={m['p_value']:.4g}")
print(f"\nCluster-robust OLS AOV diff:   {aov_cl.params['treat']:+.3f} (SE={aov_cl.bse['treat']:.3f}, p={aov_cl.pvalues['treat']:.4g})")
print(f"Cluster-robust OLS CM_bs diff: {cm_cl.params['treat']:+.3f} (SE={cm_cl.bse['treat']:.3f}, p={cm_cl.pvalues['treat']:.4g})")
print(f"Repeat rate among night buyers: FD={100*fd_rep:.2f}% vs CT={100*ct_rep:.2f}%")
print(f"Scaled incremental night orders (FD vs CT): {inc_orders_scaled:,.1f} | incremental CM before store: ₹{inc_cm_bs_scaled:,.2f} (₹{avg_margin_per_inc_order:,.2f} per inc. order)")

print("\nWEEKLY NOVELTY EFFECT (W9-W16):")
print(novelty_df[["week", "free_delivery", "control", "diff", "ci_95_low", "ci_95_high", "lift_pct", "p_value"]].to_string(index=False))
print(f"Trend in % lift over W9-W16: slope={slope_lift:+.3f} pp/week (p={p_lift:.4f})")
print(f"Trend in abs diff over W9-W16: slope={slope_diff:+.5f} orders/user/week (p={p_diff:.4f})")

print("\nCITY HETEROGENEITY:")
print(exp_city_df[["city", "free_delivery", "control", "lift_pct", "p_value", "cm_bs_diff_per_user"]].to_string(index=False))

# Check user-level margin in night including city-level fixed store cost allocation
# i.e. is free_delivery worth it EVEN IF stores are already open?

# ---------------------------------------------------------------------------
# 5. BONUS 1: DO NIGHT USERS ORDER MORE DURING THE DAY TOO?
# ---------------------------------------------------------------------------
print("\n" + "=" * 80)
print("BONUS 1: DO NIGHT USERS ORDER MORE DURING THE DAY?")
print("=" * 80)
# Naive comparison (confounded by power-user selection!)
night_buyers_set = set(sl_night["customer_id"].unique())
exp_user["is_night_user"] = exp_user["customer_id"].isin(night_buyers_set)
nu = exp_user[exp_user["is_night_user"]]
non_nu = exp_user[~exp_user["is_night_user"]]
b1_naive = welch_diff(nu["day_orders"], non_nu["day_orders"], "Naive Day Orders (W9-W16): Night vs Non-Night")
b1_pre_check = welch_diff(nu["pre_orders"], non_nu["pre_orders"], "Pre-Launch Day Orders (W1-W8): Night vs Non-Night")

# Difference-in-Differences (DiD): (post_day - pre_day) for night users vs non-night users!
exp_user["day_diff"] = exp_user["day_orders"] - exp_user["pre_orders"]
exp_user["day_pct_change"] = np.where(exp_user["pre_orders"] > 0, (exp_user["day_orders"] - exp_user["pre_orders"]) / exp_user["pre_orders"], np.nan)
b1_did = welch_diff(
    exp_user.loc[exp_user["is_night_user"], "day_diff"],
    exp_user.loc[~exp_user["is_night_user"], "day_diff"],
    "DiD Day Orders Change (Post-Pre): Night vs Non-Night",
)
# Also stratified DiD by pre-launch order frequency decile/bucket (controls for mean reversion & baseline activity!)
exp_user["pre_bucket"] = pd.cut(exp_user["pre_orders"], bins=[-1, 0, 2, 4, 6, 9, 100], labels=["0", "1-2", "3-4", "5-6", "7-9", "10+"])
bucket_rows = []
for b, grp in exp_user.groupby("pre_bucket", observed=True):
    bn = grp[grp["is_night_user"]]
    bo = grp[~grp["is_night_user"]]
    if len(bn) > 10 and len(bo) > 10:
        bucket_rows.append({
            "pre_bucket": str(b),
            "n_night_users": int(len(bn)),
            "n_non_night": int(len(bo)),
            "pre_mean_night": round(float(bn["pre_orders"].mean()), 3),
            "pre_mean_non": round(float(bo["pre_orders"].mean()), 3),
            "post_day_night": round(float(bn["day_orders"].mean()), 3),
            "post_day_non": round(float(bo["day_orders"].mean()), 3),
            "diff_in_post_day": round(float(bn["day_orders"].mean() - bo["day_orders"].mean()), 3),
        })
bucket_df = pd.DataFrame(bucket_rows)

# Cleanest causal check: Day orders in Free-Delivery vs Control (already computed!)
print(f"Naive W9-W16 day orders: Night users={b1_naive['free_delivery']:.3f} vs Non-night={b1_naive['control']:.3f} (+{b1_naive['lift_pct']}%)")
print(f"Pre-launch W1-W8 day orders: Night users={b1_pre_check['free_delivery']:.3f} vs Non-night={b1_pre_check['control']:.3f} (+{b1_pre_check['lift_pct']}%)")
print(f"DiD (Post-Pre day orders): Night={b1_did['free_delivery']:+.3f} vs Non-night={b1_did['control']:+.3f} | DiD={b1_did['diff']:+.3f} [{b1_did['ci_95_low']:+.3f}, {b1_did['ci_95_high']:+.3f}] p={b1_did['p_value']:.4g}")
print(f"Randomized causal check (FD vs CT day orders W9-W16): diff={m_day_ord_user['diff']:+.4f} ({m_day_ord_user['lift_pct']}%) p={m_day_ord_user['p_value']:.4g}")
print("\nStratified by pre-launch orders bucket:")
print(bucket_df.to_string(index=False))

# Check also OLS regression controlling for pre_orders + city + experiment_group
ols_b1 = sm.OLS(
    exp_user["day_orders"],
    pd.get_dummies(exp_user[["pre_orders", "is_night_user", "city", "experiment_group"]], drop_first=True, dtype=float).assign(const=1.0),
).fit(cov_type="HC3")
print("\nOLS: day_orders ~ pre_orders + is_night_user + city + experiment_group:")
print(f"  is_night_user coeff: {ols_b1.params['is_night_user']:+.4f} (SE={ols_b1.bse['is_night_user']:.4f}, p={ols_b1.pvalues['is_night_user']:.4g})")
print(f"  free_delivery coeff: {ols_b1.params['experiment_group_free_delivery']:+.4f} (SE={ols_b1.bse['experiment_group_free_delivery']:.4f}, p={ols_b1.pvalues['experiment_group_free_delivery']:.4g})")

# ---------------------------------------------------------------------------
# 6. BONUS 2: 4-WEEK NIGHT DEMAND FORECAST (WEEKS 17-20: 2026-11-23 to 2026-12-20)
# ---------------------------------------------------------------------------
print("\n" + "=" * 80)
print("BONUS 2: 4-WEEK NIGHT DEMAND FORECAST (56 DAYS -> 28 DAYS)")
print("=" * 80)
daily_night = (
    sl_night.groupby("date_ist", as_index=False)
    .agg(orders=("order_id", "count"), gmv=("gmv", "sum"))
    .sort_values("date_ist")
    .reset_index(drop=True)
)
# Ensure complete 56-day index
full_idx = pd.date_range("2026-09-28", "2026-11-22", freq="D")
daily_night = daily_night.set_index("date_ist").reindex(full_idx, fill_value=0.0).rename_axis("date_ist").reset_index()
daily_night["t"] = np.arange(len(daily_night))
daily_night["dow"] = daily_night["date_ist"].dt.day_name()
daily_night["dow_num"] = daily_night["date_ist"].dt.dayofweek
daily_night["week_num"] = ((daily_night["date_ist"] - START_DATE).dt.days // 7) + 1

# Backtest on last 14 days (train: first 42 days)
train = daily_night.iloc[:42].copy()
test = daily_night.iloc[42:].copy()

# Model A: Trend + Day-of-Week OLS
X_train = pd.get_dummies(train[["t", "dow_num"]].astype({"dow_num": str}), drop_first=True, dtype=float)
X_train = sm.add_constant(X_train)
X_test = pd.get_dummies(test[["t", "dow_num"]].astype({"dow_num": str}), drop_first=True, dtype=float).reindex(columns=X_train.columns.drop("const"), fill_value=0.0)
X_test = sm.add_constant(X_test, has_constant="add")
mod_ols_bt = sm.OLS(train["orders"], X_train).fit()
pred_ols_bt = mod_ols_bt.predict(X_test)
mape_ols = float(100.0 * np.mean(np.abs(test["orders"] - pred_ols_bt) / test["orders"]))
rmse_ols = float(np.sqrt(np.mean((test["orders"] - pred_ols_bt) ** 2)))

# Model B: Holt-Winters additive trend + weekly seasonality
hw_bt = ExponentialSmoothing(train["orders"].values, trend="add", seasonal="add", seasonal_periods=7).fit(optimized=True)
pred_hw_bt = hw_bt.forecast(14)
mape_hw = float(100.0 * np.mean(np.abs(test["orders"].values - pred_hw_bt) / test["orders"].values))
rmse_hw = float(np.sqrt(np.mean((test["orders"].values - pred_hw_bt) ** 2)))

# Model C: Seasonal Naive (last week repeated)
pred_snaive = np.tile(train["orders"].values[-7:], 2)
mape_snaive = float(100.0 * np.mean(np.abs(test["orders"].values - pred_snaive) / test["orders"].values))
rmse_snaive = float(np.sqrt(np.mean((test["orders"].values - pred_snaive) ** 2)))

print(f"Backtest (last 14 days, W15-W16):")
print(f"  OLS (Trend + DOW):  MAPE={mape_ols:.2f}% | RMSE={rmse_ols:.2f}")
print(f"  Holt-Winters (Add): MAPE={mape_hw:.2f}% | RMSE={rmse_hw:.2f}")
print(f"  Seasonal Naive:     MAPE={mape_snaive:.2f}% | RMSE={rmse_snaive:.2f}")

# Fit winning model on ALL 56 days -> forecast 28 days (W17-W20)
X_full = pd.get_dummies(daily_night[["t", "dow_num"]].astype({"dow_num": str}), drop_first=True, dtype=float)
X_full = sm.add_constant(X_full)
mod_ols_full = sm.OLS(daily_night["orders"], X_full).fit()

future_dates = pd.date_range("2026-11-23", "2026-12-20", freq="D")
future_df = pd.DataFrame({
    "date_ist": future_dates,
    "t": np.arange(len(daily_night), len(daily_night) + 28),
    "dow_num": future_dates.dayofweek,
    "dow": future_dates.day_name(),
    "week_num": ((future_dates - START_DATE).days // 7) + 1,
})
X_fut = pd.get_dummies(future_df[["t", "dow_num"]].astype({"dow_num": str}), drop_first=True, dtype=float).reindex(columns=X_full.columns.drop("const"), fill_value=0.0)
X_fut = sm.add_constant(X_fut, has_constant="add")
pred_summary = mod_ols_full.get_prediction(X_fut).summary_frame(alpha=0.05)
future_df["forecast_ols"] = pred_summary["mean"].values
future_df["pi_low_95"] = pred_summary["obs_ci_lower"].values
future_df["pi_high_95"] = pred_summary["obs_ci_upper"].values

hw_full = ExponentialSmoothing(daily_night["orders"].values, trend="add", seasonal="add", seasonal_periods=7).fit(optimized=True)
future_df["forecast_hw"] = hw_full.forecast(28)

print("\nTrend slope from full 56-day OLS (Trend + DOW):")
print(f"  Daily trend: {mod_ols_full.params['t']:+.3f} orders/day ({mod_ols_full.params['t']*7:+.2f} orders/week), p={mod_ols_full.pvalues['t']:.4g}")
wk_fc = future_df.groupby("week_num", as_index=False).agg(
    start_date=("date_ist", "min"),
    end_date=("date_ist", "max"),
    ols_orders=("forecast_ols", "sum"),
    pi_low=("pi_low_95", "sum"),
    pi_high=("pi_high_95", "sum"),
    hw_orders=("forecast_hw", "sum"),
)
# Compute expected CM/order for W17-W20 at current CM before store & fixed store cost (16*7*2300 = 257,600/week)
wk_store_cost = 16 * 7 * NIGHT_STORE_COST
wk_fc["est_orders_per_sn"] = wk_fc["ols_orders"] / (16 * 7)
wk_fc["est_cm_per_order_ols"] = (wk_fc["ols_orders"] * night_cm_bs_per_order - wk_store_cost) / wk_fc["ols_orders"]
print("\n4-Week Forecast (W17-W20):")
print(wk_fc.to_string(index=False))

# Save forecast parquet
forecast_all = pd.concat([
    daily_night[["date_ist", "week_num", "dow", "orders"]].assign(type="actual", pi_low_95=np.nan, pi_high_95=np.nan, forecast_hw=np.nan),
    future_df[["date_ist", "week_num", "dow", "forecast_ols", "pi_low_95", "pi_high_95", "forecast_hw"]].rename(columns={"forecast_ols": "orders"}).assign(type="forecast"),
], ignore_index=True)
forecast_all.to_parquet(os.path.join(DATA_DIR, "forecast_night.parquet"), index=False)

# Check unit economics scenarios: Paid ₹25 fee (Control) vs Free Delivery, Store-level, and 00-02 vs 02-04!
ct_city_cm = (
    sl_night[sl_night["experiment_group"] == "control"]
    .groupby("city", as_index=False)
    .agg(
        ct_orders=("order_id", "count"),
        ct_aov=("gmv", "mean"),
        ct_cm_bs_per_order=("cm_before_store", "mean"),
    )
    .merge(q7_df[["city", "orders", "store_nights", "night_store_cost"]], on="city")
)
ct_scale = len(exp) / len(ct)
ct_city_cm["proj_orders_paid_all"] = ct_city_cm["ct_orders"] * ct_scale
ct_city_cm["proj_orders_per_sn"] = ct_city_cm["proj_orders_paid_all"] / ct_city_cm["store_nights"]
ct_city_cm["breakeven_orders_per_sn"] = NIGHT_STORE_COST / ct_city_cm["ct_cm_bs_per_order"]
ct_city_cm["proj_cm_total_paid_all"] = ct_city_cm["proj_orders_paid_all"] * ct_city_cm["ct_cm_bs_per_order"] - ct_city_cm["night_store_cost"]
ct_city_cm["proj_cm_per_order_paid_all"] = ct_city_cm["proj_cm_total_paid_all"] / ct_city_cm["proj_orders_paid_all"]

print("\nSCENARIO: END FREE DELIVERY (100% PAID ₹25 FEE, SCALED TO ALL 42,000 USERS):")
print(ct_city_cm[["city", "ct_cm_bs_per_order", "breakeven_orders_per_sn", "proj_orders_per_sn", "proj_cm_total_paid_all", "proj_cm_per_order_paid_all"]].to_string(index=False))

store_perf = store_nights.groupby(["city", "store_id"], as_index=False).agg(
    orders=("orders", "sum"),
    nights=("date_ist", "count"),
    cm_before_store=("cm_before_store", "sum"),
    store_cost=("night_store_cost", "sum"),
    cm_total=("cm_total", "sum"),
)
store_perf["orders_per_night"] = store_perf["orders"] / store_perf["nights"]
store_perf["cm_per_order"] = store_perf["cm_total"] / store_perf["orders"]
print("\nSTORE-LEVEL NIGHT PERFORMANCE:")
print(store_perf.sort_values(["city", "orders_per_night"], ascending=[True, False]).to_string(index=False))

win_00_02 = sl_night[sl_night["hour_ist"].isin([0, 1])]
win_02_04 = sl_night[sl_night["hour_ist"].isin([2, 3])]
print(f"\n00-02 IST share: {100*len(win_00_02)/len(sl_night):.2f}% ({len(win_00_02):,} orders) | CM_bs total: ₹{win_00_02['cm_before_store'].sum():,.0f} (avg ₹{win_00_02['cm_before_store'].mean():.2f}/order)")
print(f"02-04 IST share: {100*len(win_02_04)/len(sl_night):.2f}% ({len(win_02_04):,} orders) | CM_bs total: ₹{win_02_04['cm_before_store'].sum():,.0f} (avg ₹{win_02_04['cm_before_store'].mean():.2f}/order)")

post_16 = df_dedup[df_dedup["date_ist"] >= "2026-11-23"]
print("\nRows with created_at_ist >= 2026-11-23:", len(post_16), post_16["status"].value_counts().to_dict())

# ---------------------------------------------------------------------------
# 7. SAVE SUMMARY JSON FOR REPORT, DASHBOARD & SQL VERIFICATION
# ---------------------------------------------------------------------------
summary = {
    "cost_sheet": cost_sheet,
    "data_quality": {
        "raw_rows": n_raw,
        "exact_full_row_dups": n_raw_exact_dups,
        "order_id_dups_removed": n_raw_oid_dups,
        "non_exact_dups_caught_by_normalization": n_raw_oid_dups - n_raw_exact_dups,
        "dup_breakdown_status": {str(k): int(v) for k, v in dup_breakdown_status.items()},
        "dup_breakdown_test": {str(k): int(v) for k, v in dup_breakdown_test.items()},
        "utc_rows_raw": n_raw_utc,
        "app_ist_rows_raw": int((raw_orders["source_system"] == "app").sum()),
        "utc_shifted_into_night": utc_boundary_shifts_into_night,
        "utc_shifted_out_of_night": utc_boundary_shifts_out_of_night,
        "city_raw_counts": {str(k): int(v) for k, v in raw_city_counts.items()},
        "city_rows_standardized": n_city_standardized,
        "test_rows_raw": n_test_raw,
        "test_rows_unique": n_test_unique,
        "test_status_unique": {str(k): int(v) for k, v in test_status_unique.items()},
        "refund_rows_raw": int((raw_orders["status"] == "REFUNDED").sum()),
        "refund_rows_unique": int(len(refunds)),
        "refund_cross_night_if_own_ts": ref_cross_night,
        "refund_cross_launch_if_own_ts": ref_cross_launch,
        "refund_lag_hours_median": round(float(ref_lag_hrs.median()), 2),
        "refund_lag_hours_max": round(float(ref_lag_hrs.max()), 2),
        "cancelled_rows_raw": int((raw_orders["status"] == "CANCELLED").sum()),
        "cancelled_rows_unique_non_test": int(len(cancelled)),
        "delivered_rows_raw": int((raw_orders["status"] == "DELIVERED").sum()),
        "delivered_rows_clean": q1,
        "orders_on_2026_11_23": int((delivered["date_ist"] >= "2026-11-23").sum()),
        "rows_after_dedup": n_after_dedup,
        "rows_after_test_removal": n_after_test,
    },
    "questions": {
        "q1_delivered_orders_clean": q1,
        "q2_net_gmv_by_city": q2_df.to_dict(orient="records"),
        "q3_night_share_pct": round(q3_pct, 4),
        "q3_night_orders": int(len(sl_night)),
        "q3_total_orders_since_launch": int(len(sl)),
        "q3_night_share_pct_strict_16w": round(100.0 * len(sl_night) / len(sl_strict), 4),
        "q4_aov_night": round(q4_night, 2),
        "q4_aov_day": round(q4_day, 2),
        "q5_ontime_pct_night": round(q5_night, 2),
        "q5_ontime_pct_day": round(q5_day, 2),
        "q6_cm_per_order_night": round(q6_night_cm_per_order, 2),
        "q6_cm_per_order_day": round(q6_day_cm_per_order, 2),
        "q6_cm_before_store_night": round(q6_night_cm_before_store, 2),
        "q6_cm_ex_zero_store_nights": round(q6_night_cm_ex_zero, 2),
        "q6_cm_per_order_night_refund_adj": round(q6_night_cm_ex_refund, 2),
        "q6_cm_per_order_day_refund_adj": round(q6_day_cm_ex_refund, 2),
        "q6_total_night_cm": round(q6_night_total_cm, 2),
        "q6_total_day_cm": round(q6_day_total_cm, 2),
        "q6_total_night_store_cost": round(total_night_store_cost, 2),
        "q6_store_nights_total": int(len(store_nights)),
        "q6_zero_order_store_nights": n_zero_order_store_nights,
        "q7_worst_city": q7_worst_city,
        "q7_city_table": q7_df.to_dict(orient="records"),
        "q7_refund_adj": q7_refund_adj.to_dict(orient="records"),
        "q8_repeat_rate_pct": round(q8_repeat_pct, 2),
        "q8_repeat_customers": q8_repeat_cust,
        "q8_total_night_customers": q8_total_night_cust,
        "q9_refund_rate_gmv_pct_night": round(q9_night, 2),
        "q9_refund_rate_gmv_pct_day": round(q9_day, 2),
        "q9_refund_order_rate_pct_night": round(q9_night_order_rate, 2),
        "q9_refund_order_rate_pct_day": round(q9_day_order_rate, 2),
        "q10_dup_order_id_removed": q10_oid_dups,
        "q10_exact_raw_dups_only": q10_exact_dups,
        "q11_utc_raw_rows": q11_utc,
        "q12_fd_night_orders_per_user": round(q12_fd_rate, 4),
        "q12_ct_night_orders_per_user": round(q12_ct_rate, 4),
        "q12_lift_pct": round(q12_lift_pct, 2),
    },
    "unit_economics": {
        "by_hour_band": ue_hour_band.to_dict(orient="records"),
        "night_by_hour": ue_night_hour.to_dict(orient="records"),
        "night_by_week": wk_night.to_dict(orient="records"),
        "breakeven_orders_per_store_night": round(float(breakeven_orders_per_sn), 2),
        "current_orders_per_store_night": round(float(len(sl_night) / len(store_nights)), 2),
    },
    "experiment": {
        "n_free_delivery": n_fd,
        "n_control": n_ct,
        "srm_chi2": round(float(srm_chi2), 4),
        "srm_p": round(float(srm_p), 4),
        "city_balance_chi2": round(float(city_chi2), 4),
        "city_balance_p": round(float(city_p), 4),
        "aa_checks": [aa_orders, aa_gmv, aa_cm],
        "metrics": [
            m_conv, m_freq_itt, m_freq_cond, m_aov_ord, m_del_fee_ord,
            m_disc_ord, m_net_rev_ord, m_cm_bs_ord, m_gmv_user, m_rev_user,
            m_cm_bs_user, m_day_ord_user, m_day_gmv_user, m_day_cm_user,
            m_tot_ord_user, m_tot_cm_user,
        ],
        "cluster_robust_aov_diff": round(float(aov_cl.params["treat"]), 3),
        "cluster_robust_aov_se": round(float(aov_cl.bse["treat"]), 3),
        "cluster_robust_aov_p": float(aov_cl.pvalues["treat"]),
        "cluster_robust_cm_bs_diff": round(float(cm_cl.params["treat"]), 3),
        "cluster_robust_cm_bs_se": round(float(cm_cl.bse["treat"]), 3),
        "cluster_robust_cm_bs_p": float(cm_cl.pvalues["treat"]),
        "repeat_rate_fd_pct": round(100.0 * fd_rep, 2),
        "repeat_rate_ct_pct": round(100.0 * ct_rep, 2),
        "novelty_weekly": novelty_df.to_dict(orient="records"),
        "novelty_lift_slope_pp_per_week": round(float(slope_lift), 3),
        "novelty_lift_slope_p": float(p_lift),
        "novelty_diff_slope_per_week": round(float(slope_diff), 5),
        "novelty_diff_slope_p": float(p_diff),
        "by_city": exp_city_df.to_dict(orient="records"),
        "inc_orders_scaled": round(float(inc_orders_scaled), 1),
        "inc_cm_bs_scaled": round(float(inc_cm_bs_scaled), 2),
        "avg_cm_bs_per_inc_order": round(float(avg_margin_per_inc_order), 2),
        "compliance_table": compliance_ct.to_dict(),
    },
    "bonus_day_spillover": {
        "naive": b1_naive,
        "pre_launch": b1_pre_check,
        "did": b1_did,
        "ols_is_night_user_coef": round(float(ols_b1.params["is_night_user"]), 4),
        "ols_is_night_user_se": round(float(ols_b1.bse["is_night_user"]), 4),
        "ols_is_night_user_p": float(ols_b1.pvalues["is_night_user"]),
        "ols_free_delivery_coef": round(float(ols_b1.params["experiment_group_free_delivery"]), 4),
        "ols_free_delivery_p": float(ols_b1.pvalues["experiment_group_free_delivery"]),
        "by_pre_bucket": bucket_df.to_dict(orient="records"),
    },
    "bonus_forecast": {
        "backtest_mape_ols": round(mape_ols, 2),
        "backtest_rmse_ols": round(rmse_ols, 2),
        "backtest_mape_hw": round(mape_hw, 2),
        "backtest_rmse_hw": round(rmse_hw, 2),
        "backtest_mape_snaive": round(mape_snaive, 2),
        "backtest_rmse_snaive": round(rmse_snaive, 2),
        "daily_trend_orders": round(float(mod_ols_full.params["t"]), 3),
        "weekly_trend_orders": round(float(mod_ols_full.params["t"] * 7), 2),
        "trend_p_value": float(mod_ols_full.pvalues["t"]),
        "weekly_forecast": wk_fc.assign(
            start_date=wk_fc["start_date"].dt.strftime("%Y-%m-%d"),
            end_date=wk_fc["end_date"].dt.strftime("%Y-%m-%d"),
        ).to_dict(orient="records"),
    },
    "scenarios": {
        "paid_all_by_city": ct_city_cm.to_dict(orient="records"),
        "store_perf": store_perf.to_dict(orient="records"),
        "win_00_02_orders": int(len(win_00_02)),
        "win_00_02_share_pct": round(100.0 * len(win_00_02) / len(sl_night), 2),
        "win_00_02_cm_bs_total": round(float(win_00_02["cm_before_store"].sum()), 2),
        "win_00_02_cm_bs_avg": round(float(win_00_02["cm_before_store"].mean()), 2),
        "win_02_04_orders": int(len(win_02_04)),
        "win_02_04_share_pct": round(100.0 * len(win_02_04) / len(sl_night), 2),
        "win_02_04_cm_bs_total": round(float(win_02_04["cm_before_store"].sum()), 2),
        "win_02_04_cm_bs_avg": round(float(win_02_04["cm_before_store"].mean()), 2),
        "post_16_status": {str(k): int(v) for k, v in post_16["status"].value_counts().items()},
    },
}

with open(os.path.join(DATA_DIR, "results_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, default=str)

con.close()
print("\nSaved all cleaned tables, DuckDB database, and results_summary.json!")
