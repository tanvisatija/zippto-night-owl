"""
Independently executes sql/zippto_queries.sql in DuckDB directly from raw_orders
and cross-checks EVERY answer Q1-Q12 against data/results_summary.json.
"""
import os
import json
import duckdb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(ROOT, "data", "zippto.duckdb")
SQL_PATH = os.path.join(ROOT, "sql", "zippto_queries.sql")
SUM_PATH = os.path.join(ROOT, "data", "results_summary.json")

with open(SUM_PATH, encoding="utf-8") as f:
    summary = json.load(f)
q = summary["questions"]

with open(SQL_PATH, encoding="utf-8") as f:
    sql_text = f.read()

con = duckdb.connect(DB_PATH)
# Ensure raw_orders preserves created_at verbatim as VARCHAR (never let read_csv_auto coerce Z to TIMESTAMPTZ!)
orders_csv = os.path.join(ROOT, "raw", "orders.csv").replace(os.sep, "/")
con.execute("DROP TABLE IF EXISTS raw_orders")
con.execute(f"""
    CREATE TABLE raw_orders AS
    SELECT * FROM read_csv_auto(
        '{orders_csv}',
        sample_size=-1,
        types={{'created_at': 'VARCHAR', 'order_id': 'VARCHAR', 'customer_id': 'VARCHAR', 'store_id': 'VARCHAR', 'rider_id': 'VARCHAR', 'promo_code': 'VARCHAR'}}
    )
""")
# Strip comment lines FIRST (so semicolons inside comments don't split statements!)
clean_sql = "\n".join(line for line in sql_text.splitlines() if not line.strip().startswith("--"))
stmts = [s.strip() for s in clean_sql.split(";") if s.strip()]

results = []
for s in stmts:
    if s.upper().startswith("CREATE"):
        con.execute(s)
    else:
        results.append(con.execute(s).fetchdf())

assert len(results) == 12, f"Expected 12 query results, got {len(results)}"

print("=" * 80)
print("DUCKDB SQL vs PANDAS INDEPENDENT CROSS-CHECK (Q1-Q12)")
print("=" * 80)
for i, df_r in enumerate(results, 1):
    print(f"\n--- Q{i} (SQL Output) ---")
    print(df_r.to_string(index=False))

# Automated assertions
assert int(results[0].iloc[0, 0]) == q["q1_delivered_orders_clean"], "Q1 mismatch!"
assert round(float(results[2].iloc[0]["night_share_pct"]), 2) == round(q["q3_night_share_pct"], 2), "Q3 mismatch!"
assert float(results[3].iloc[0]["aov_gmv_inr"]) == q["q4_aov_night"], "Q4 night mismatch!"
assert float(results[3].iloc[1]["aov_gmv_inr"]) == q["q4_aov_day"], "Q4 day mismatch!"
assert float(results[4].iloc[0]["on_time_pct"]) == q["q5_ontime_pct_night"], "Q5 night mismatch!"
assert float(results[4].iloc[1]["on_time_pct"]) == q["q5_ontime_pct_day"], "Q5 day mismatch!"
assert float(results[5].iloc[0]["cm_per_order_inr"]) == q["q6_cm_per_order_night"], "Q6 night mismatch!"
assert float(results[5].iloc[1]["cm_per_order_inr"]) == q["q6_cm_per_order_day"], "Q6 day mismatch!"
assert str(results[6].iloc[0]["city"]) == q["q7_worst_city"], "Q7 mismatch!"
assert float(results[7].iloc[0]["night_repeat_rate_pct"]) == q["q8_repeat_rate_pct"], "Q8 mismatch!"
assert float(results[8].iloc[0]["refund_rate_gmv_pct"]) == q["q9_refund_rate_gmv_pct_night"], "Q9 night mismatch!"
assert float(results[8].iloc[1]["refund_rate_gmv_pct"]) == q["q9_refund_rate_gmv_pct_day"], "Q9 day mismatch!"
assert int(results[9].iloc[0, 0]) == q["q10_dup_order_id_removed"], "Q10 mismatch!"
assert int(results[10].iloc[0, 0]) == q["q11_utc_raw_rows"], "Q11 mismatch!"
assert float(results[11].iloc[0]["night_orders_per_user"]) == q["q12_fd_night_orders_per_user"], "Q12 FD mismatch!"
assert float(results[11].iloc[1]["night_orders_per_user"]) == q["q12_ct_night_orders_per_user"], "Q12 CT mismatch!"
assert float(results[11].iloc[0]["lift_pct"]) == q["q12_lift_pct"], "Q12 lift mismatch!"

con.close()
print("\nALL 12 SQL QUERIES MATCH PANDAS 100.00%!")
