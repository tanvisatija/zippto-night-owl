"""
Deep Data Quality Audit for Zippto Night Owl v1.1
Inspects every table, column, edge case, and planted anomaly.
"""
import os
import json
import pandas as pd
import numpy as np

RAW_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "raw")

orders = pd.read_csv(os.path.join(RAW_DIR, "orders.csv"), dtype={"order_id": str, "customer_id": str, "store_id": str, "rider_id": str})
customers = pd.read_csv(os.path.join(RAW_DIR, "customers.csv"), dtype=str)
stores = pd.read_csv(os.path.join(RAW_DIR, "stores.csv"))
riders = pd.read_csv(os.path.join(RAW_DIR, "riders.csv"), dtype=str)
exp = pd.read_csv(os.path.join(RAW_DIR, "experiment_assignment.csv"), dtype=str)
rider_cost = pd.read_csv(os.path.join(RAW_DIR, "cost_rider_by_hour.csv"))
with open(os.path.join(RAW_DIR, "cost_sheet.json")) as f:
    cost_sheet = json.load(f)

print("=" * 80)
print("1. SHAPES & COLUMNS")
print("=" * 80)
for name, df in [("orders", orders), ("customers", customers), ("stores", stores), ("riders", riders), ("experiment", exp), ("rider_cost", rider_cost)]:
    print(f"{name:12s}: {df.shape} | nulls: {df.isna().sum().to_dict()}")

print("\n" + "=" * 80)
print("2. ORDERS CATEGORICAL DISTRIBUTIONS")
print("=" * 80)
for col in ["source_system", "status", "is_test", "promo_code", "promised_minutes", "delivery_fee"]:
    print(f"\n--- {col} ---")
    print(orders[col].value_counts(dropna=False))

print("\n--- city (raw exact repr) ---")
for val, cnt in orders["city"].value_counts(dropna=False).items():
    print(f"  {repr(val):25s}: {cnt:,}")

print("\n" + "=" * 80)
print("3. TIMESTAMPS & SOURCE_SYSTEM CHECK")
print("=" * 80)
for src, grp in orders.groupby("source_system", dropna=False):
    has_z = grp["created_at"].astype(str).str.endswith("Z")
    has_t = grp["created_at"].astype(str).str.contains("T")
    print(f"source_system={repr(src)}: n={len(grp):,}, ends_with_Z={has_z.sum():,}, contains_T={has_t.sum():,}")
    print("  sample:", grp["created_at"].head(3).tolist())

# Any row ending with Z not in legacy_pos, or vice versa?
ends_z = orders["created_at"].astype(str).str.endswith("Z")
print("\nCross-tab source_system vs ends_with_Z:")
print(pd.crosstab(orders["source_system"].fillna("NULL"), ends_z, margins=True))
# Check other timezone markers like +00:00, +05:30, IST, UTC
other_tz = orders["created_at"].astype(str).str.contains(r"\+|IST|UTC", regex=True)
print(f"Rows containing +, IST, or UTC: {other_tz.sum()}")
# Check timestamp format regexes
fmt_iso_z = orders["created_at"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
fmt_space = orders["created_at"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")
print(f"Matches ISO Z: {fmt_iso_z.sum():,} | Matches space: {fmt_space.sum():,} | Other: {(~(fmt_iso_z | fmt_space)).sum():,}")
if (~(fmt_iso_z | fmt_space)).sum() > 0:
    print("Other samples:", orders.loc[~(fmt_iso_z | fmt_space), "created_at"].head(10).tolist())

print("\n" + "=" * 80)
print("4. DUPLICATES ANALYSIS")
print("=" * 80)
print(f"Exact full-row duplicates (keep='first'): {orders.duplicated().sum():,}")
print(f"Duplicate order_id (keep='first'):        {orders.duplicated(subset=['order_id']).sum():,}")
print(f"Exact dups - order_id dups diff:          {orders.duplicated(subset=['order_id']).sum() - orders.duplicated().sum():,}")

# Breakdown of duplicate order_ids by status, is_test, source_system
dup_ids = orders[orders.duplicated(subset=["order_id"], keep=False)]
print(f"Total rows involved in duplicate order_ids: {len(dup_ids):,} ({dup_ids['order_id'].nunique():,} unique order_ids)")
print("Duplicate order_id counts value_counts:", dup_ids["order_id"].value_counts().value_counts().to_dict())
print("Duplicate rows by status:")
print(orders[orders.duplicated(subset=["order_id"], keep="first")]["status"].value_counts(dropna=False))
print("Duplicate rows by is_test:")
print(orders[orders.duplicated(subset=["order_id"], keep="first")]["is_test"].value_counts(dropna=False))
print("Duplicate rows by ends_with_Z:")
print(ends_z[orders.duplicated(subset=["order_id"], keep="first")].value_counts())

# Inspect order_ids that have duplicate order_id but NOT exact full row match
non_exact = dup_ids[~dup_ids.duplicated(keep=False)]
print(f"Rows with dup order_id where NOT all columns identical: {len(non_exact):,}")
if len(non_exact) > 0:
    sample_oid = non_exact["order_id"].iloc[0]
    print(non_exact[non_exact["order_id"] == sample_oid].to_string())

print("\nCheck exact dup count BEFORE vs AFTER filtering test/refund/etc.:")
print("  Exact dup total:", orders.duplicated().sum())
print("  Dup order_id total:", orders.duplicated(subset=["order_id"]).sum())
print("  Dup order_id among is_test==False:", orders[~orders["is_test"]].duplicated(subset=["order_id"]).sum())
print("  Dup order_id among status=='DELIVERED':", orders[orders["status"] == "DELIVERED"].duplicated(subset=["order_id"]).sum())
print("  Dup order_id among status=='DELIVERED' & is_test==False:", orders[(orders["status"] == "DELIVERED") & (~orders["is_test"])].duplicated(subset=["order_id"]).sum())
print("  Dup order_id among status=='REFUNDED':", orders[orders["status"] == "REFUNDED"].duplicated(subset=["order_id"]).sum())
print("  Dup order_id among status=='CANCELLED':", orders[orders["status"] == "CANCELLED"].duplicated(subset=["order_id"]).sum())

print("\n" + "=" * 80)
print("5. TEST ORDERS ANALYSIS")
print("=" * 80)
print(orders[orders["is_test"]].head(10).to_string())
print("Test orders by status:", orders[orders["is_test"]]["status"].value_counts().to_dict())
print("Test orders by city:", orders[orders["is_test"]]["city"].value_counts().to_dict())
print("Test orders by customer_id top 10:", orders[orders["is_test"]]["customer_id"].value_counts().head(10).to_dict())
print("Check if customer_id contains 'TEST':", orders["customer_id"].str.contains("TEST", case=False, na=False).sum())
print("Check if order_id contains 'TEST':", orders["order_id"].str.contains("TEST", case=False, na=False).sum())
print("Check if any customer_id in orders is NOT in customers:", (~orders["customer_id"].isin(customers["customer_id"])).sum())
print("  Those customer_ids:", orders.loc[~orders["customer_id"].isin(customers["customer_id"]), "customer_id"].unique()[:20])
print("Check if any customer_id in orders is NOT in experiment:", (~orders["customer_id"].isin(exp["customer_id"])).sum())
print("Check if any store_id in orders is NOT in stores:", (~orders["store_id"].isin(stores["store_id"])).sum())
print("Check if any rider_id in orders is NOT in riders:", (~orders["rider_id"].isin(riders["rider_id"])).sum())
print("Check orders with gmv <= 0 by status:")
print(orders[orders["gmv"] <= 0]["status"].value_counts(dropna=False))
print("Check orders with gmv == 0 or extreme gmv:")
print(orders.groupby("status")["gmv"].describe().to_string())

print("\n" + "=" * 80)
print("6. REFUNDS ANALYSIS")
print("=" * 80)
refunds = orders[orders["status"] == "REFUNDED"].copy()
print(f"Total REFUNDED rows: {len(refunds):,}, unique order_id: {refunds['order_id'].nunique():,}")
print("Sample order_id patterns:", refunds["order_id"].head(10).tolist())
print("All REFUNDED order_ids end with -R?:", refunds["order_id"].str.endswith("-R").all())
refunds["base_order_id"] = refunds["order_id"].str.replace(r"-R$", "", regex=True)
non_ref_ids = set(orders[orders["status"] != "REFUNDED"]["order_id"])
print("REFUNDED rows whose base_order_id exists in non-refund rows:", refunds["base_order_id"].isin(non_ref_ids).sum())
print("REFUNDED rows with duplicate base_order_id (before dedup):", refunds["base_order_id"].duplicated().sum())
ref_dedup = refunds.drop_duplicates(subset=["order_id"])
print("REFUNDED rows with duplicate base_order_id (after order_id dedup):", ref_dedup["base_order_id"].duplicated().sum())
# Compare refund row status/city/customer/store/created_at/gmv with parent order
parents = orders[orders["order_id"].isin(ref_dedup["base_order_id"])].drop_duplicates(subset=["order_id"])
print("Parent order statuses for refunds:", parents["status"].value_counts().to_dict())
merged_ref = ref_dedup.merge(parents, left_on="base_order_id", right_on="order_id", suffixes=("_ref", "_orig"))
print(f"Matched refunds to parent: {len(merged_ref):,}")
print("Refund gmv == -orig gmv?:", pd.Series(np.isclose(merged_ref["gmv_ref"], -merged_ref["gmv_orig"])).value_counts().to_dict())
print("Refund gmv / -orig gmv summary:")
ratio = merged_ref["gmv_ref"] / (-merged_ref["gmv_orig"])
print(ratio.describe())
print("Refund discount/delivery_fee non-zero:", (merged_ref["discount_ref"] != 0).sum(), (merged_ref["delivery_fee_ref"] != 0).sum())
print("Refund is_test breakdown:", ref_dedup["is_test"].value_counts().to_dict())
print("Parent is_test breakdown:", merged_ref["is_test_orig"].value_counts().to_dict())
print("Refund created_at == orig created_at?:", (merged_ref["created_at_ref"] == merged_ref["created_at_orig"]).value_counts().to_dict())
print("Refund source_system == orig source_system?:", (merged_ref["source_system_ref"] == merged_ref["source_system_orig"]).value_counts().to_dict())

# Also verify ALL 3702 dup pairs are identical AFTER cleaning city & UTC->IST
tmp_dup = orders.copy()
city_map_check = {
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru", "blr": "Bengaluru",
    "mumbai": "Mumbai", "bombay": "Mumbai",
    "gurugram": "Gurugram", "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad", "hyd": "Hyderabad"
}
tmp_dup["city_clean"] = tmp_dup["city"].astype(str).str.strip().str.lower().map(city_map_check)
ts_c = pd.to_datetime(tmp_dup["created_at"].str.replace("Z", "", regex=False), format="mixed")
tmp_dup["ts_ist"] = ts_c + pd.to_timedelta(np.where(tmp_dup["source_system"] == "legacy_pos", 330, 0), unit="m")
check_cols = ["order_id", "customer_id", "store_id", "rider_id", "city_clean", "ts_ist", "status", "gmv", "discount", "delivery_fee", "promo_code", "promised_minutes", "delivered_minutes", "is_test"]
print("\nDUP CHECK AFTER CLEANING city & UTC->IST:")
print("  Exact dup rows on cleaned cols:", tmp_dup.duplicated(subset=check_cols).sum())
print("  Unique order_id dups:          ", tmp_dup.duplicated(subset=["order_id"]).sum())
mismatch = tmp_dup[tmp_dup.duplicated(subset=["order_id"], keep=False) & ~tmp_dup.duplicated(subset=check_cols, keep=False)]
print("  Still mismatching dup rows:    ", len(mismatch))
if len(mismatch) > 0:
    print(mismatch.head(6).to_string())

print("\n" + "=" * 80)
print("7. OTHER DIMENSIONS & CROSS-CHECKS")
print("=" * 80)
print("customers unique ids:", customers["customer_id"].nunique(), "len:", len(customers))
print("customers city:", customers["city"].value_counts(dropna=False).to_dict())
print("customers signup_date min/max:", customers["signup_date"].min(), customers["signup_date"].max())
print("experiment unique ids:", exp["customer_id"].nunique(), "len:", len(exp))
print("experiment groups:", exp["experiment_group"].value_counts(dropna=False).to_dict())
print("experiment assigned_at:", exp["assigned_at"].value_counts(dropna=False).to_dict())
print("riders unique ids:", riders["rider_id"].nunique(), "len:", len(riders))
print("riders city:", riders["city"].value_counts(dropna=False).to_dict())
print("stores count:", len(stores), "night_enabled:", stores["night_enabled"].value_counts().to_dict())

# Check city mismatch between orders (cleaned) and stores
city_map = {
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru", "blr": "Bengaluru",
    "mumbai": "Mumbai", "bombay": "Mumbai", "mum": "Mumbai",
    "gurugram": "Gurugram", "gurgaon": "Gurugram", "ggn": "Gurugram",
    "hyderabad": "Hyderabad", "hyd": "Hyderabad"
}
tmp = orders.copy()
tmp["city_clean"] = tmp["city"].astype(str).str.strip().str.lower().map(city_map)
print("Unmapped city values:", tmp.loc[tmp["city_clean"].isna(), "city"].unique())
tmp_s = tmp.merge(stores[["store_id", "city", "night_enabled"]], on="store_id", suffixes=("", "_store"))
print("City mismatch between cleaned order city and store city:", (tmp_s["city_clean"] != tmp_s["city_store"]).sum())
if (tmp_s["city_clean"] != tmp_s["city_store"]).sum() > 0:
    print(tmp_s[tmp_s["city_clean"] != tmp_s["city_store"]][["order_id", "city", "city_clean", "store_id", "city_store", "is_test"]].head(10))

print("\nCheck night_enabled stores vs night orders:")
# Parse timestamps to IST
ist_ts = pd.to_datetime(orders["created_at"].str.replace("Z", "", regex=False), format="mixed")
is_utc = orders["created_at"].str.endswith("Z")
ist_ts = ist_ts + pd.to_timedelta(np.where(is_utc, 330, 0), unit="m")
tmp_s["ts_ist"] = ist_ts
tmp_s["hour_ist"] = tmp_s["ts_ist"].dt.hour
print("Min/Max ts_ist:", tmp_s["ts_ist"].min(), tmp_s["ts_ist"].max())
deliv = tmp_s[(tmp_s["status"] == "DELIVERED") & (~tmp_s["is_test"])].drop_duplicates(subset=["order_id"])
print("Delivered night orders (00:00-04:00 IST) by night_enabled:")
night_deliv = deliv[(deliv["hour_ist"] >= 0) & (deliv["hour_ist"] < 4)]
print(night_deliv["night_enabled"].value_counts(dropna=False))
print("Night orders by date min/max:", night_deliv["ts_ist"].min(), night_deliv["ts_ist"].max())
print("Night orders BEFORE 2026-09-28:", (night_deliv["ts_ist"] < "2026-09-28").sum())
print("Night orders ON/AFTER 2026-09-28:", (night_deliv["ts_ist"] >= "2026-09-28").sum())
print("Night orders by hour_ist:", night_deliv["hour_ist"].value_counts().sort_index().to_dict())
print("Delivered orders by hour_ist:")
print(deliv["hour_ist"].value_counts().sort_index().to_dict())
print("\nDelivered minutes stats (DELIVERED, non-test, dedup):")
print(deliv["delivered_minutes"].describe())
print("Missing delivered_minutes:", deliv["delivered_minutes"].isna().sum())
print("Negative delivered_minutes:", (deliv["delivered_minutes"] < 0).sum())
print("Missing discount/gmv/delivery_fee:", deliv[["discount", "gmv", "delivery_fee"]].isna().sum().to_dict())
print("Orders where discount > gmv:", (deliv["discount"] > deliv["gmv"]).sum())
print("Orders where discount < 0 or delivery_fee < 0:", ((deliv["discount"] < 0) | (deliv["delivery_fee"] < 0)).sum())
print("\nAudit complete!")
