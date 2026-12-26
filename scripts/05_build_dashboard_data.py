"""
Builds a compact, fast-loading parquet subset for Streamlit Community Cloud
while keeping 100% of rows (316,981 delivered orders) and every filter/drilldown column.
"""
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")

df = pd.read_parquet(os.path.join(DATA_DIR, "orders_clean.parquet"))

# Keep only columns needed by the Streamlit dashboard & Ask-the-Data chat
keep_cols = [
    "order_id", "customer_id", "store_id", "city", "created_at_ist", "date_ist",
    "hour_ist", "hour_band", "day_part", "is_night", "since_launch", "week_num",
    "dow", "dow_num", "experiment_group", "promo_code", "gmv", "discount",
    "delivery_fee", "refund_amount", "is_refunded", "net_gmv", "net_revenue",
    "rider_cost_per_order", "packaging_cost", "cm_before_store",
    "allocated_store_cost", "cm_order_incl_active_store", "is_on_time",
    "promised_minutes", "delivered_minutes", "night_enabled",
]
dash = df[keep_cols].copy()

# Downcast for ultra-fast loading & tiny repo footprint
for c in ["city", "hour_band", "day_part", "dow", "experiment_group", "promo_code", "store_id"]:
    dash[c] = dash[c].astype("category")
for c in ["hour_ist", "week_num", "dow_num", "promised_minutes"]:
    dash[c] = dash[c].astype("int16")
for c in ["gmv", "discount", "delivery_fee", "refund_amount", "net_gmv", "net_revenue",
          "rider_cost_per_order", "packaging_cost", "cm_before_store",
          "allocated_store_cost", "cm_order_incl_active_store", "delivered_minutes"]:
    dash[c] = dash[c].astype("float32")

out = os.path.join(DATA_DIR, "orders_dashboard.parquet")
dash.to_parquet(out, index=False, compression="zstd", compression_level=9)
print(f"Saved {out}: {os.path.getsize(out)/1024/1024:.2f} MB ({len(dash):,} rows)")
