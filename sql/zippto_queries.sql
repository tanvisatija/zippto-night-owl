-- =============================================================================
-- Zippto Night Owl (v1.1) — Reproducible DuckDB SQL Queries
-- Covers: Data Cleaning Pipeline (M1), All 12 Business Questions (M3),
--         Unit Economics (M2), and Experiment Readout (M4)
--
-- Usage (DuckDB):
--   Load raw tables: raw_orders, customers, stores, riders,
--                    experiment_assignment, cost_rider_by_hour
--   Then run any query below.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- M1: CANONICAL CLEANING CTE PIPELINE
-- -----------------------------------------------------------------------------
CREATE OR REPLACE VIEW v_orders_normalized AS
SELECT
    order_id,
    customer_id,
    store_id,
    rider_id,
    city AS city_raw,
    CASE LOWER(TRIM(city))
        WHEN 'bengaluru' THEN 'Bengaluru'
        WHEN 'bangalore' THEN 'Bengaluru'
        WHEN 'blr'       THEN 'Bengaluru'
        WHEN 'mumbai'    THEN 'Mumbai'
        WHEN 'bombay'    THEN 'Mumbai'
        WHEN 'gurugram'  THEN 'Gurugram'
        WHEN 'gurgaon'   THEN 'Gurugram'
        WHEN 'hyderabad' THEN 'Hyderabad'
        WHEN 'hyd'       THEN 'Hyderabad'
        ELSE TRIM(city)
    END AS city,
    created_at AS created_at_raw,
    source_system,
    -- Convert legacy_pos UTC timestamps (+05:30) to IST; app rows are already IST
    CASE
        WHEN source_system = 'legacy_pos' OR RIGHT(created_at, 1) = 'Z'
            THEN CAST(REPLACE(REPLACE(created_at, 'T', ' '), 'Z', '') AS TIMESTAMP) + INTERVAL 330 MINUTE
        ELSE CAST(created_at AS TIMESTAMP)
    END AS created_at_ist,
    status,
    gmv,
    discount,
    delivery_fee,
    promo_code,
    promised_minutes,
    delivered_minutes,
    is_test
FROM raw_orders;

-- Deduplicate on order_id AFTER city & UTC->IST normalization
CREATE OR REPLACE VIEW v_orders_dedup AS
SELECT * EXCLUDE (rn)
FROM (
    SELECT *,
           ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY created_at_ist, source_system) AS rn
    FROM v_orders_normalized
)
WHERE rn = 1;

-- Separate refunds (linked to parent order_id by stripping '-R')
CREATE OR REPLACE VIEW v_refunds_agg AS
SELECT
    REGEXP_REPLACE(order_id, '-R$', '') AS base_order_id,
    SUM(-gmv) AS refund_amount,
    COUNT(*) AS refund_rows
FROM v_orders_dedup
WHERE status = 'REFUNDED' AND NOT is_test
GROUP BY 1;

-- Final clean delivered orders (316,981 rows across all 16 weeks)
CREATE OR REPLACE VIEW v_delivered_clean AS
SELECT
    o.*,
    DATE_TRUNC('day', o.created_at_ist) AS date_ist,
    EXTRACT(HOUR FROM o.created_at_ist)::INT AS hour_ist,
    (EXTRACT(HOUR FROM o.created_at_ist) BETWEEN 0 AND 3) AS is_night,
    (o.created_at_ist >= TIMESTAMP '2026-09-28 00:00:00') AS since_launch,
    (o.delivered_minutes <= o.promised_minutes) AS is_on_time,
    COALESCE(r.refund_amount, 0.0) AS refund_amount,
    (o.gmv - COALESCE(r.refund_amount, 0.0)) AS net_gmv,
    (0.22 * (o.gmv - o.discount) + o.delivery_fee) AS net_revenue,
    rc.rider_cost_per_order,
    7.0 AS packaging_cost,
    (0.22 * (o.gmv - o.discount) + o.delivery_fee) - rc.rider_cost_per_order - 7.0 AS cm_before_store,
    s.night_enabled,
    e.experiment_group
FROM v_orders_dedup o
LEFT JOIN v_refunds_agg r ON o.order_id = r.base_order_id
LEFT JOIN cost_rider_by_hour rc ON EXTRACT(HOUR FROM o.created_at_ist)::INT = rc.hour
LEFT JOIN stores s ON o.store_id = s.store_id
LEFT JOIN experiment_assignment e ON o.customer_id = e.customer_id
WHERE o.status = 'DELIVERED' AND NOT o.is_test;

-- Complete store-nights calendar (16 night-enabled stores x 56 nights = 896 store-nights)
CREATE OR REPLACE VIEW v_store_nights AS
WITH dates AS (
    SELECT UNNEST(GENERATE_SERIES(DATE '2026-09-28', DATE '2026-11-22', INTERVAL 1 DAY))::TIMESTAMP AS date_ist
),
night_stores AS (
    SELECT store_id, city FROM stores WHERE night_enabled = TRUE
),
cal AS (
    SELECT ns.store_id, ns.city, d.date_ist
    FROM night_stores ns
    CROSS JOIN dates d
),
agg AS (
    SELECT store_id, date_ist, COUNT(*) AS orders, SUM(cm_before_store) AS cm_before_store
    FROM v_delivered_clean
    WHERE is_night AND since_launch
    GROUP BY 1, 2
)
SELECT
    c.store_id,
    c.city,
    c.date_ist,
    COALESCE(a.orders, 0) AS orders,
    COALESCE(a.cm_before_store, 0.0) AS cm_before_store,
    2300.0 AS night_store_cost,
    COALESCE(a.cm_before_store, 0.0) - 2300.0 AS cm_total
FROM cal c
LEFT JOIN agg a ON c.store_id = a.store_id AND c.date_ist = a.date_ist;


-- =============================================================================
-- M3: THE 12 BUSINESS QUESTIONS
-- =============================================================================

-- Q1: How many delivered orders are there after cleaning (all 16 weeks)?
SELECT COUNT(*) AS delivered_orders_clean
FROM v_delivered_clean;

-- Q2: Net GMV (GMV minus refunds) by city since launch, ranked.
SELECT
    RANK() OVER (ORDER BY SUM(net_gmv) DESC) AS city_rank,
    city,
    COUNT(*) AS delivered_orders,
    ROUND(SUM(gmv), 2) AS gross_gmv_inr,
    ROUND(SUM(refund_amount), 2) AS refunds_inr,
    ROUND(SUM(net_gmv), 2) AS net_gmv_inr
FROM v_delivered_clean
WHERE since_launch
GROUP BY city
ORDER BY net_gmv_inr DESC;

-- Q3: Share of orders since launch that are night orders (%).
SELECT
    COUNT(*) FILTER (WHERE is_night) AS night_orders,
    COUNT(*) AS total_orders_since_launch,
    ROUND(100.0 * COUNT(*) FILTER (WHERE is_night) / COUNT(*), 2) AS night_share_pct
FROM v_delivered_clean
WHERE since_launch;

-- Q4: Average order value (GMV) of night and day orders since launch.
SELECT
    CASE WHEN is_night THEN 'Night (00:00-04:00 IST)' ELSE 'Day (04:00-24:00 IST)' END AS day_part,
    COUNT(*) AS orders,
    ROUND(AVG(gmv), 2) AS aov_gmv_inr
FROM v_delivered_clean
WHERE since_launch
GROUP BY 1
ORDER BY 1 DESC;

-- Q5: On-time % (delivered <= promised minutes) for night and day since launch.
SELECT
    CASE WHEN is_night THEN 'Night (00:00-04:00 IST)' ELSE 'Day (04:00-24:00 IST)' END AS day_part,
    COUNT(*) AS orders,
    COUNT(*) FILTER (WHERE is_on_time) AS on_time_orders,
    ROUND(100.0 * AVG(CASE WHEN is_on_time THEN 1.0 ELSE 0.0 END), 2) AS on_time_pct
FROM v_delivered_clean
WHERE since_launch
GROUP BY 1
ORDER BY 1 DESC;

-- Q6: Contribution margin per order for night and day since launch
--     (incl. store-nights with zero orders).
WITH night_store_total AS (
    SELECT SUM(night_store_cost) AS total_store_cost, COUNT(*) AS total_store_nights
    FROM v_store_nights
)
SELECT
    CASE WHEN d.is_night THEN 'Night (00:00-04:00 IST)' ELSE 'Day (04:00-24:00 IST)' END AS day_part,
    COUNT(*) AS orders,
    ROUND(AVG(d.net_revenue), 2) AS avg_net_revenue_inr,
    ROUND(AVG(d.rider_cost_per_order), 2) AS avg_rider_cost_inr,
    ROUND(AVG(d.packaging_cost), 2) AS avg_packaging_cost_inr,
    ROUND(CASE WHEN d.is_night THEN MAX(nst.total_store_cost) / COUNT(*) ELSE 0.0 END, 2) AS avg_night_store_cost_inr,
    ROUND(
        (SUM(d.cm_before_store) - CASE WHEN d.is_night THEN MAX(nst.total_store_cost) ELSE 0.0 END) / COUNT(*),
        2
    ) AS cm_per_order_inr
FROM v_delivered_clean d
CROSS JOIN night_store_total nst
WHERE d.since_launch
GROUP BY d.is_night
ORDER BY d.is_night DESC;

-- Q7: Which city has the most negative contribution margin per night order?
WITH city_store_cost AS (
    SELECT
        city,
        COUNT(*) AS store_nights,
        COUNT(*) FILTER (WHERE orders = 0) AS zero_order_store_nights,
        SUM(night_store_cost) AS total_store_cost
    FROM v_store_nights
    GROUP BY city
)
SELECT
    d.city,
    COUNT(*) AS night_orders,
    csc.store_nights,
    csc.zero_order_store_nights,
    ROUND(AVG(d.cm_before_store), 2) AS cm_before_store_per_order,
    ROUND(csc.total_store_cost / COUNT(*), 2) AS store_cost_per_order,
    ROUND((SUM(d.cm_before_store) - csc.total_store_cost) / COUNT(*), 2) AS cm_per_night_order_inr
FROM v_delivered_clean d
JOIN city_store_cost csc ON d.city = csc.city
WHERE d.since_launch AND d.is_night
GROUP BY d.city, csc.store_nights, csc.zero_order_store_nights, csc.total_store_cost
ORDER BY cm_per_night_order_inr ASC;

-- Q8: Night repeat rate (% of night customers since launch with >= 2 night orders).
WITH cust_night AS (
    SELECT customer_id, COUNT(*) AS night_orders
    FROM v_delivered_clean
    WHERE since_launch AND is_night
    GROUP BY customer_id
)
SELECT
    COUNT(*) AS night_customers,
    COUNT(*) FILTER (WHERE night_orders >= 2) AS repeat_customers,
    ROUND(100.0 * COUNT(*) FILTER (WHERE night_orders >= 2) / COUNT(*), 2) AS night_repeat_rate_pct
FROM cust_night;

-- Q9: Refund rate (refunded GMV as % of GMV) for night and day since launch.
SELECT
    CASE WHEN is_night THEN 'Night (00:00-04:00 IST)' ELSE 'Day (04:00-24:00 IST)' END AS day_part,
    ROUND(SUM(refund_amount), 2) AS refunded_gmv_inr,
    ROUND(SUM(gmv), 2) AS gross_gmv_inr,
    ROUND(100.0 * SUM(refund_amount) / SUM(gmv), 2) AS refund_rate_gmv_pct
FROM v_delivered_clean
WHERE since_launch
GROUP BY 1
ORDER BY 1 DESC;

-- Q10: How many duplicate order rows did you remove?
SELECT
    COUNT(*) - COUNT(DISTINCT order_id) AS duplicate_order_id_rows_removed
FROM v_orders_normalized;

-- Q11: How many raw rows have timestamps stamped in UTC?
SELECT
    COUNT(*) AS utc_raw_rows
FROM raw_orders
WHERE source_system = 'legacy_pos' OR RIGHT(created_at, 1) = 'Z';

-- Q12: Experiment — night orders per assigned user (free_delivery vs control) and % lift.
WITH user_night AS (
    SELECT
        e.customer_id,
        e.experiment_group,
        COUNT(d.order_id) AS night_orders
    FROM experiment_assignment e
    LEFT JOIN v_delivered_clean d
        ON e.customer_id = d.customer_id
       AND d.since_launch
       AND d.is_night
    GROUP BY 1, 2
),
grp AS (
    SELECT
        experiment_group,
        COUNT(*) AS assigned_users,
        SUM(night_orders) AS total_night_orders,
        AVG(night_orders) AS night_orders_per_user
    FROM user_night
    GROUP BY 1
)
SELECT
    experiment_group,
    assigned_users,
    total_night_orders,
    ROUND(night_orders_per_user, 4) AS night_orders_per_user,
    ROUND(
        100.0 * (
            MAX(CASE WHEN experiment_group = 'free_delivery' THEN night_orders_per_user END) OVER ()
            - MAX(CASE WHEN experiment_group = 'control' THEN night_orders_per_user END) OVER ()
        ) / MAX(CASE WHEN experiment_group = 'control' THEN night_orders_per_user END) OVER (),
        2
    ) AS lift_pct
FROM grp
ORDER BY experiment_group DESC;
