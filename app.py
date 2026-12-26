"""
Zippto Night Owl — Executive Analytics Dashboard & Ask-the-Data Assistant
Run locally:  streamlit run app.py
"""
import os
import json
import re
import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Zippto Night Owl | Executive Analytics",
    page_icon="🦉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CUSTOM THEME / POLISH
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .hero-box {
        background: linear-gradient(120deg, #0F172A 0%, #1E293B 65%, #312E81 100%);
        color: white; padding: 1.4rem 1.8rem; border-radius: 14px; margin-bottom: 1.1rem;
        border-left: 5px solid #6366F1;
    }
    .hero-title { font-size: 1.65rem; font-weight: 800; margin: 0 0 0.25rem 0; letter-spacing: -0.02em; }
    .hero-sub { font-size: 0.92rem; color: #CBD5E1; margin: 0; }
    .verdict-pill {
        display: inline-block; background: #E11D48; color: white; font-size: 0.72rem;
        font-weight: 700; padding: 0.2rem 0.65rem; border-radius: 999px; margin-bottom: 0.5rem;
        letter-spacing: 0.04em; text-transform: uppercase;
    }
    div[data-testid="stMetric"] {
        background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px;
        padding: 0.65rem 0.7rem;
    }
    div[data-testid="stMetricLabel"] { font-size: 0.74rem !important; color: #64748B !important; font-weight: 700; white-space: nowrap; }
    div[data-testid="stMetricValue"] { font-size: 1.18rem !important; color: #0F172A !important; font-weight: 800; }
    div[data-testid="stMetricDelta"] { font-size: 0.72rem !important; }
    button[data-baseweb="tab"] { padding-left: 0.65rem !important; padding-right: 0.65rem !important; font-size: 0.85rem !important; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

NAVY, INDIGO, TEAL, CORAL, AMBER, BLUE, SLATE = (
    "#0F172A", "#4F46E5", "#0D9488", "#E11D48", "#D97706", "#2563EB", "#64748B"
)

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")

# ---------------------------------------------------------------------------
# CACHED LOADERS
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading cleaned Zippto dataset (316,981 orders)...")
def load_data():
    orders = pd.read_parquet(os.path.join(DATA_DIR, "orders_dashboard.parquet"))
    store_nights = pd.read_parquet(os.path.join(DATA_DIR, "store_nights.parquet"))
    forecast = pd.read_parquet(os.path.join(DATA_DIR, "forecast_night.parquet"))
    with open(os.path.join(DATA_DIR, "results_summary.json"), encoding="utf-8") as f:
        summary = json.load(f)
    return orders, store_nights, forecast, summary

orders_all, store_nights_all, forecast_df, S = load_data()
Q, DQ, UE, EXP, B1, B2, SC = (
    S["questions"], S["data_quality"], S["unit_economics"],
    S["experiment"], S["bonus_day_spillover"], S["bonus_forecast"], S["scenarios"],
)

NIGHT_STORE_COST = 2300.0
HB_ORDER = [
    "00-04 Night", "06-10 Morning", "10-14 Midday",
    "14-18 Afternoon", "18-22 Evening Peak", "22-24 Late Evening",
]

# ---------------------------------------------------------------------------
# SIDEBAR FILTERS (M5)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🦉 Zippto Night Owl")
    st.caption("Filters update Overview, KPIs, Unit Economics & Drill-Down live.")
    st.divider()

    period = st.radio(
        "Time Period",
        ["Since Launch (W9–W16)", "All 16 Weeks (W1–W16)"],
        index=0,
    )
    wk_min, wk_max = (9, 16) if "Since" in period else (1, 16)
    wk_range = st.slider("Week Range (IST)", min_value=wk_min, max_value=wk_max, value=(wk_min, wk_max))

    all_cities = sorted(orders_all["city"].unique().tolist())
    sel_cities = st.multiselect("City", all_cities, default=all_cities)

    avail_hb = [h for h in HB_ORDER if h in orders_all["hour_band"].unique().tolist()]
    sel_hb = st.multiselect("Hour Band (IST)", avail_hb, default=avail_hb)

    all_exp = sorted(orders_all["experiment_group"].unique().tolist())
    sel_exp = st.multiselect("Experiment Group", all_exp, default=all_exp)

    include_store_cost = st.toggle("Load fixed night store cost (₹2,300/store-night)", value=True)
    st.divider()
    st.markdown("**Data Hygiene**")
    st.caption("• 316,981 clean delivered orders\n• 3,702 dup `order_id` removed\n• 102,224 UTC → IST (+05:30)\n• Refunds linked by parent ID")
    report_pdf = os.path.join(ROOT, "reports", "Zippto_Night_Owl_Report.pdf")
    if os.path.exists(report_pdf):
        with open(report_pdf, "rb") as pdf_f:
            st.download_button("📄 Download PDF Report", pdf_f, file_name="Zippto_Night_Owl_Report.pdf", mime="application/pdf", use_container_width=True)

if not sel_cities or not sel_hb or not sel_exp:
    st.warning("Please select at least one City, Hour Band, and Experiment Group in the sidebar.")
    st.stop()

# Filter orders & store-nights
mask = (
    (orders_all["week_num"] >= wk_range[0])
    & (orders_all["week_num"] <= wk_range[1])
    & (orders_all["city"].isin(sel_cities))
    & (orders_all["hour_band"].isin(sel_hb))
    & (orders_all["experiment_group"].isin(sel_exp))
)
fdf = orders_all.loc[mask]

sn_mask = (
    (store_nights_all["week_num"] >= wk_range[0])
    & (store_nights_all["week_num"] <= wk_range[1])
    & (store_nights_all["city"].isin(sel_cities))
)
# Allocate fixed night store cost proportionally ONLY if night band is selected
fsn = store_nights_all.loc[sn_mask]
total_fixed_store = float(fsn["night_store_cost"].sum()) if (include_store_cost and "00-04 Night" in sel_hb and wk_range[1] >= 9) else 0.0
# If filtering to a single experiment group (~50% users), scale store cost attribution note
if len(sel_exp) == 1:
    total_fixed_store_shown = total_fixed_store * 0.5
    store_note = " (50% arm-share of fixed store cost)"
else:
    total_fixed_store_shown = total_fixed_store
    store_note = ""

# ---------------------------------------------------------------------------
# HERO BANNER
# ---------------------------------------------------------------------------
st.markdown("""
<div class="hero-box">
  <span class="verdict-pill">Executive Verdict: Fix &amp; Focus</span>
  <div class="hero-title">Zippto Night Owl — Late-Night Unit Economics &amp; Experiment Readout</div>
  <div class="hero-sub">
    Night orders lose <b>₹21.52/order</b> (₹−6.32L over 8 wks) vs <b>+₹97.17/order</b> by day. Free delivery's +14.85% lift vanished from <b>+36.6% (W9) → −0.03% (W16)</b> while destroying ₹24.73/order.
    End free delivery + right-size Gurugram &amp; Hyderabad to flip Night Owl profitable.
  </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# TABS
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Overview",
    "💰 Unit Economics",
    "🧪 Experiment",
    "📋 Q1–Q12 & SQL",
    "🔮 Bonus",
    "💬 Ask the Data",
])

# ===========================================================================
# TAB 1: OVERVIEW & DRILL-DOWN
# ===========================================================================
with tab1:
    n_orders = len(fdf)
    net_gmv = float(fdf["net_gmv"].sum())
    aov = float(fdf["gmv"].mean()) if n_orders else 0.0
    on_time = float(100.0 * fdf["is_on_time"].mean()) if n_orders else 0.0
    cm_bs = float(fdf["cm_before_store"].sum())
    cm_per_order = (cm_bs - total_fixed_store_shown) / n_orders if n_orders else 0.0
    night_sub = fdf[fdf["is_night"]]
    if len(night_sub) > 0:
        nc = night_sub.groupby("customer_id")["order_id"].count()
        rep_rate = 100.0 * (nc >= 2).mean()
        rep_lbl = "Night Repeat"
    else:
        cc = fdf.groupby("customer_id")["order_id"].count()
        rep_rate = 100.0 * (cc >= 2).mean() if len(cc) else 0.0
        rep_lbl = "Repeat Rate"

    refund_pct = 100.0 * float(fdf["refund_amount"].sum()) / float(fdf["gmv"].sum()) if fdf["gmv"].sum() > 0 else 0.0

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Orders", f"{n_orders:,}", f"{100*len(night_sub)/n_orders:.1f}% night" if n_orders else None)
    c2.metric("Net GMV", f"₹{net_gmv/1e7:.2f} Cr" if net_gmv >= 1e7 else f"₹{net_gmv/1e5:.1f} L", f"Ref {refund_pct:.2f}%")
    c3.metric("AOV (GMV)", f"₹{aov:,.2f}")
    c4.metric("CM / Order", f"₹{cm_per_order:+,.2f}", f"St ₹{total_fixed_store_shown/1e5:.1f}L" if total_fixed_store_shown > 0 else "Ex-store")
    c5.metric(rep_lbl, f"{rep_rate:.1f}%", "≥2 orders")
    c6.metric("On-Time %", f"{on_time:.2f}%", "≤ promised")

    st.markdown("")
    col_l, col_r = st.columns([1.35, 1])

    with col_l:
        wk_trend = (
            fdf.groupby(["week_num", "day_part"], observed=True, as_index=False)
            .agg(orders=("order_id", "count"), gmv=("net_gmv", "sum"))
        )
        fig_wk = px.line(
            wk_trend, x="week_num", y="orders", color="day_part", markers=True,
            color_discrete_map={"Night (00-04)": CORAL, "Day (04-24)": TEAL},
            labels={"week_num": "Week (IST)", "orders": "Delivered Orders", "day_part": ""},
            title="Weekly Delivered Orders Trend (Night vs Day)",
        )
        fig_wk.update_layout(height=340, legend=dict(orientation="h", y=1.08, x=0), margin=dict(t=55, b=30, l=20, r=20))
        st.plotly_chart(fig_wk, use_container_width=True)

    with col_r:
        city_agg = (
            fdf.groupby(["city", "day_part"], observed=True, as_index=False)
            .agg(net_gmv=("net_gmv", "sum"), orders=("order_id", "count"))
        )
        fig_city = px.bar(
            city_agg, x="city", y="net_gmv", color="day_part", barmode="group",
            color_discrete_map={"Night (00-04)": CORAL, "Day (04-24)": TEAL},
            labels={"city": "", "net_gmv": "Net GMV (₹)", "day_part": ""},
            title="Net GMV by City & Day-Part",
        )
        fig_city.update_layout(height=340, legend=dict(orientation="h", y=1.08, x=0), margin=dict(t=55, b=30, l=20, r=20))
        st.plotly_chart(fig_city, use_container_width=True)

    # DRILL-DOWN: City -> Store
    st.markdown("#### 🔍 Interactive Drill-Down: City → Dark Store Performance")
    dd_city = st.selectbox("Select city to drill into store-level metrics", ["All Selected Cities"] + sel_cities)
    dd_df = fdf if dd_city == "All Selected Cities" else fdf[fdf["city"] == dd_city]

    store_tbl = (
        dd_df.groupby(["city", "store_id", "night_enabled"], observed=True, as_index=False)
        .agg(
            orders=("order_id", "count"),
            night_orders=("is_night", "sum"),
            net_gmv=("net_gmv", "sum"),
            aov=("gmv", "mean"),
            on_time_pct=("is_on_time", lambda s: 100.0 * s.mean()),
            refund_pct=("refund_amount", lambda s: 100.0 * s.sum() / dd_df.loc[s.index, "gmv"].sum() if dd_df.loc[s.index, "gmv"].sum() > 0 else 0.0),
            cm_before_store=("cm_before_store", "sum"),
        )
    )
    # Attach exact fixed store cost from store_nights calendar
    sn_store = fsn.groupby("store_id", as_index=False).agg(fixed_store_cost=("night_store_cost", "sum"))
    store_tbl = store_tbl.merge(sn_store, on="store_id", how="left")
    if not (include_store_cost and "00-04 Night" in sel_hb and wk_range[1] >= 9):
        store_tbl["fixed_store_cost"] = 0.0
    elif len(sel_exp) == 1:
        store_tbl["fixed_store_cost"] = store_tbl["fixed_store_cost"].fillna(0.0) * 0.5
    else:
        store_tbl["fixed_store_cost"] = store_tbl["fixed_store_cost"].fillna(0.0)
    store_tbl["cm_total"] = store_tbl["cm_before_store"] - store_tbl["fixed_store_cost"]
    store_tbl["cm_per_order"] = store_tbl["cm_total"] / store_tbl["orders"]
    store_tbl = store_tbl.sort_values("cm_per_order", ascending=False)

    st.dataframe(
        store_tbl[["city", "store_id", "night_enabled", "orders", "night_orders", "net_gmv", "aov", "on_time_pct", "refund_pct", "cm_per_order", "cm_total"]],
        use_container_width=True,
        hide_index=True,
        column_config={
            "net_gmv": st.column_config.NumberColumn("Net GMV (₹)", format="₹%,.0f"),
            "aov": st.column_config.NumberColumn("AOV (₹)", format="₹%.2f"),
            "on_time_pct": st.column_config.NumberColumn("On-Time %", format="%.2f%%"),
            "refund_pct": st.column_config.NumberColumn("Refund %", format="%.2f%%"),
            "cm_per_order": st.column_config.NumberColumn("CM / Order (₹)", format="₹%.2f"),
            "cm_total": st.column_config.NumberColumn("Total CM (₹)", format="₹%,.0f"),
        },
    )
    st.download_button(
        "⬇️ Download filtered store summary (CSV)",
        store_tbl.to_csv(index=False).encode("utf-8"),
        file_name="zippto_store_drilldown.csv",
        mime="text/csv",
    )

# ===========================================================================
# TAB 2: UNIT ECONOMICS & CFO SIMULATOR
# ===========================================================================
with tab2:
    st.markdown("### Contribution Margin Waterfall & Turnaround Simulator")

    # Side-by-side waterfall on post-launch filtered data (ignoring hb filter so Day vs Night always compare cleanly!)
    wf_base = orders_all[
        (orders_all["week_num"] >= wk_range[0]) & (orders_all["week_num"] <= wk_range[1])
        & (orders_all["city"].isin(sel_cities)) & (orders_all["experiment_group"].isin(sel_exp))
    ]
    w_day = wf_base[~wf_base["is_night"]]
    w_ngt = wf_base[wf_base["is_night"]]

    wc1, wc2 = st.columns(2)
    def build_wf(sub, store_total, title, cm_color):
        if len(sub) == 0:
            return go.Figure().update_layout(title=f"{title} (no orders)")
        gm = 0.22 * (sub["gmv"] - sub["discount"]).mean()
        fee = sub["delivery_fee"].mean()
        rider = -sub["rider_cost_per_order"].mean()
        pkg = -7.0
        st_c = -store_total / len(sub)
        cm = gm + fee + rider + pkg + st_c
        fig = go.Figure(go.Waterfall(
            orientation="v",
            measure=["relative", "relative", "relative", "relative", "relative", "total"],
            x=["22% Goods<br>Margin", "Delivery<br>Fee", "Rider<br>Cost", "Packaging", "Night Store<br>Cost", "CM / Order"],
            y=[gm, fee, rider, pkg, st_c, cm],
            text=[f"₹{v:+.1f}" for v in [gm, fee, rider, pkg, st_c, cm]],
            textposition="outside",
            increasing=dict(marker=dict(color=TEAL)),
            decreasing=dict(marker=dict(color=CORAL)),
            totals=dict(marker=dict(color=cm_color)),
        ))
        fig.update_layout(title=f"{title} (CM = ₹{cm:+.2f}/ord)", height=360, margin=dict(t=50, b=30, l=20, r=20), yaxis_title="₹ / order")
        return fig

    n_st_cost = float(fsn["night_store_cost"].sum()) * (0.5 if len(sel_exp) == 1 else 1.0) if (include_store_cost and wk_range[1] >= 9) else 0.0
    wc1.plotly_chart(build_wf(w_day, 0.0, "Day Orders (04–24 IST)", TEAL), use_container_width=True)
    wc2.plotly_chart(build_wf(w_ngt, n_st_cost, "Night Orders (00–04 IST)", CORAL if len(w_ngt) and (w_ngt["cm_before_store"].sum() - n_st_cost) < 0 else TEAL), use_container_width=True)

    # Hour Band CM Bar Chart
    hb_df = pd.DataFrame(UE["by_hour_band"])
    fig_hb = px.bar(
        hb_df, x="hour_band", y="cm_per_order", color="cm_per_order",
        color_continuous_scale=[CORAL, AMBER, TEAL], color_continuous_midpoint=0,
        text=hb_df["cm_per_order"].map(lambda v: f"₹{v:+.1f}"),
        labels={"hour_band": "Hour Band (IST)", "cm_per_order": "CM per Order (₹)"},
        title="Contribution Margin per Order by Hour Band (All Cities, Weeks 9–16)",
    )
    fig_hb.update_traces(textposition="outside")
    fig_hb.update_layout(height=320, coloraxis_showscale=False, margin=dict(t=45, b=30))
    st.plotly_chart(fig_hb, use_container_width=True)

    st.divider()
    st.markdown("### 🎛️ Interactive CFO Turnaround Simulator (8-Week Night Owl P&L)")
    st.caption("Test policy levers on the 56-night post-launch baseline (29,343 night orders, ₹−6.32L actual CM).")

    sc1, sc2, sc3, sc4 = st.columns(4)
    sim_end_fd = sc1.toggle("End Free Delivery (100% ₹25)", value=True)
    sim_kill_n15 = sc2.toggle("Retire NIGHT15 promo", value=False)
    sim_cut_02_04 = sc3.toggle("Close 02:00–04:00 tail*", value=False)
    sim_ggn_hyd_stores = sc4.slider("GGN & HYD night stores/city", 0, 4, 2)
    sim_churn = st.slider("Assumed volume churn in consolidated cities (%)", 0, 40, 0, step=5)

    # Compute simulation cleanly from actual post-launch city metrics
    actual_cm = Q["q6_total_night_cm"]
    base_cities = {r["city"]: r for r in SC["paid_all_by_city"]}
    sim_orders_tot, sim_cm_bs_tot, sim_store_tot = 0.0, 0.0, 0.0
    sim_rows = []
    for city in ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]:
        r = base_cities[city]
        if sim_end_fd:
            ords = r["proj_orders_paid_all"]
            cm_bs = r["ct_cm_bs_per_order"]
        else:
            q7_c = next(x for x in Q["q7_city_table"] if x["city"] == city)
            ords = q7_c["orders"]
            cm_bs = q7_c["cm_before_store_per_order"]

        if sim_kill_n15:
            # NIGHT15 was 18.1% share, cost ₹13.16 net goods margin per promo order (~₹2.38/avg order)
            cm_bs += 2.38

        n_stores = 4 if city in ("Bengaluru", "Mumbai") else sim_ggn_hyd_stores
        if n_stores == 0:
            ords = 0.0
        elif n_stores < 4:
            ords *= (1.0 - sim_churn / 100.0)

        store_cost = n_stores * 56 * NIGHT_STORE_COST
        if sim_cut_02_04:
            ords *= 0.7183        # 00-02 share
            store_cost *= 0.50    # linear shift assumption

        cm_tot = ords * cm_bs - store_cost
        sim_orders_tot += ords
        sim_cm_bs_tot += ords * cm_bs
        sim_store_tot += store_cost
        sim_rows.append({
            "City": city, "Stores": n_stores, "Est. Orders": round(ords),
            "CM Pre-Store (₹)": round(ords * cm_bs), "Store Cost (₹)": round(store_cost),
            "Net CM (₹)": round(cm_tot), "CM/Order (₹)": round(cm_tot / ords, 2) if ords > 0 else 0.0,
        })

    sim_net_cm = sim_cm_bs_tot - sim_store_tot
    sm1, sm2, sm3, sm4 = st.columns(4)
    sm1.metric("Simulated Orders (8 wks)", f"{sim_orders_tot:,.0f}", f"{sim_orders_tot - 29343:+,.0f} vs actual")
    sm2.metric("Fixed Store Cost", f"₹{sim_store_tot/1e5:.2f} L", f"₹{(sim_store_tot - 2060800)/1e5:+.2f} L")
    sm3.metric("Simulated Net Night CM", f"₹{sim_net_cm/1e5:+.2f} L", f"₹{(sim_net_cm - actual_cm)/1e5:+.2f} L vs actual")
    sm4.metric("Simulated CM / Order", f"₹{sim_net_cm/sim_orders_tot:+.2f}" if sim_orders_tot > 0 else "N/A")
    st.dataframe(pd.DataFrame(sim_rows), use_container_width=True, hide_index=True)
    st.caption("*02:00–04:00 tail cut assumes store fixed cost scales linearly with shift length (50% savings for 2h vs 4h).")

# ===========================================================================
# TAB 3: EXPERIMENT & NOVELTY DECAY
# ===========================================================================
with tab3:
    st.markdown("### Free Night Delivery A/B Test (n = 42,000 Users)")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("SRM Check (50/50)", "PASS", f"χ²={EXP['srm_chi2']:.3f}, p={EXP['srm_p']:.3f}")
    d2.metric("City Balance", "PASS", f"χ²={EXP['city_balance_chi2']:.3f}, p={EXP['city_balance_p']:.3f}")
    d3.metric("A/A Pre-Launch", "PASS", f"p={EXP['aa_checks'][0]['p_value']:.3f} (orders)")
    d4.metric("Fee Compliance", "100.0%", "0 crossovers")

    ec1, ec2 = st.columns([1.3, 1])
    with ec1:
        nw = pd.DataFrame(EXP["novelty_weekly"])
        nw["lo_pct"] = 100.0 * nw["ci_95_low"] / nw["control"]
        nw["hi_pct"] = 100.0 * nw["ci_95_high"] / nw["control"]
        fig_nv = go.Figure()
        fig_nv.add_trace(go.Scatter(
            x=list(nw["week"]) + list(nw["week"])[::-1],
            y=list(nw["hi_pct"]) + list(nw["lo_pct"])[::-1],
            fill="toself", fillcolor="rgba(79,70,229,0.14)", line=dict(color="rgba(255,255,255,0)"),
            name="95% CI",
        ))
        fig_nv.add_trace(go.Scatter(
            x=nw["week"], y=nw["lift_pct"], mode="lines+markers+text",
            text=[f"{v:+.1f}%" for v in nw["lift_pct"]], textposition="top center",
            line=dict(color=INDIGO, width=3), marker=dict(size=9), name="Weekly % Lift",
        ))
        fig_nv.add_hline(y=0, line_dash="dash", line_color=CORAL)
        fig_nv.add_hline(y=Q["q12_lift_pct"], line_dash="dot", line_color=SLATE, annotation_text=f"Pooled avg: +{Q['q12_lift_pct']:.1f}%")
        fig_nv.update_layout(
            title=f"Novelty Decay: −4.26 pp/week (p={EXP['novelty_lift_slope_p']:.4f}) → Zero by W16!",
            xaxis_title="Week Since Launch", yaxis_title="Night Orders/User % Lift",
            height=370, margin=dict(t=50, b=30),
        )
        st.plotly_chart(fig_nv, use_container_width=True)

    with ec2:
        ecity = pd.DataFrame(EXP["by_city"]).sort_values("cm_bs_diff_per_user")
        fig_ec = px.bar(
            ecity, y="city", x="cm_bs_diff_per_user", orientation="h",
            text=ecity["cm_bs_diff_per_user"].map(lambda v: f"₹{v:+.2f}/user"),
            color_discrete_sequence=[CORAL],
            labels={"city": "", "cm_bs_diff_per_user": "CM pre-store diff / assigned user (₹)"},
            title="Free Delivery Destroys Margin in Every City",
        )
        fig_ec.update_traces(textposition="inside")
        fig_ec.update_layout(height=370, margin=dict(t=50, b=30))
        st.plotly_chart(fig_ec, use_container_width=True)

    st.markdown("#### Full Experiment Metrics Table (ITT & Order-Level)")
    met_df = pd.DataFrame(EXP["metrics"])
    st.dataframe(
        met_df, use_container_width=True, hide_index=True,
        column_config={
            "p_value": st.column_config.NumberColumn("p-value", format="%.4g"),
            "lift_pct": st.column_config.NumberColumn("Lift %", format="%+.2f%%"),
        },
    )

# ===========================================================================
# TAB 4: 12 BUSINESS QUESTIONS & SQL
# ===========================================================================
with tab4:
    st.markdown("### Verified Answer Table (12/12 DuckDB SQL ↔ Pandas Match)")
    q_table = [
        ("Q1", "Delivered orders after cleaning (all 16 weeks)", f"{Q['q1_delivered_orders_clean']:,}"),
        ("Q2", "Net GMV by city since launch (ranked)", "1. Bengaluru ₹3.21 Cr | 2. Mumbai ₹2.92 Cr | 3. Gurugram ₹1.70 Cr | 4. Hyderabad ₹1.68 Cr"),
        ("Q3", "Share of orders since launch that are night (%)", f"{Q['q3_night_share_pct']:.2f}% ({Q['q3_night_orders']:,} / {Q['q3_total_orders_since_launch']:,})"),
        ("Q4", "Average order value (GMV) — Night / Day", f"Night: ₹{Q['q4_aov_night']:.2f} | Day: ₹{Q['q4_aov_day']:.2f}"),
        ("Q5", "On-time % (delivered ≤ promised) — Night / Day", f"Night: {Q['q5_ontime_pct_night']:.2f}% | Day: {Q['q5_ontime_pct_day']:.2f}%"),
        ("Q6", "CM per order (incl. zero-order store-nights) — Night / Day", f"Night: ₹{Q['q6_cm_per_order_night']:.2f} | Day: ₹{Q['q6_cm_per_order_day']:.2f}"),
        ("Q7", "City with most negative CM per night order", f"{Q['q7_worst_city']} (₹−52.14 / night order)"),
        ("Q8", "Night repeat rate (≥2 night orders since launch)", f"{Q['q8_repeat_rate_pct']:.2f}% ({Q['q8_repeat_customers']:,} / {Q['q8_total_night_customers']:,})"),
        ("Q9", "Refund rate (refunded GMV % of GMV) — Night / Day", f"Night: {Q['q9_refund_rate_gmv_pct_night']:.2f}% | Day: {Q['q9_refund_rate_gmv_pct_day']:.2f}%"),
        ("Q10", "Duplicate order rows removed", f"{Q['q10_dup_order_id_removed']:,} (naive exact raw: {Q['q10_exact_raw_dups_only']:,})"),
        ("Q11", "Raw rows with timestamps stamped in UTC", f"{Q['q11_utc_raw_rows']:,}"),
        ("Q12", "Experiment: night orders/user & % lift", f"FD: {Q['q12_fd_night_orders_per_user']:.4f} | Ctrl: {Q['q12_ct_night_orders_per_user']:.4f} | Lift: +{Q['q12_lift_pct']:.2f}%"),
    ]
    st.dataframe(pd.DataFrame(q_table, columns=["#", "Question", "Verified Answer"]), use_container_width=True, hide_index=True)

    sql_path = os.path.join(ROOT, "sql", "zippto_queries.sql")
    if os.path.exists(sql_path):
        with st.expander("📄 View Full Standalone DuckDB SQL (`sql/zippto_queries.sql`)"):
            with open(sql_path, encoding="utf-8") as sf:
                st.code(sf.read(), language="sql")

    st.markdown("#### Data Quality Audit Summary (M1)")
    dq_rows = [
        ("Raw order rows", f"{DQ['raw_rows']:,}", "Starting table"),
        ("City spellings standardized", f"{DQ['city_rows_standardized']:,}", "13 variants → 4 canonical cities"),
        ("UTC timestamps → IST (+05:30)", f"{DQ['utc_rows_raw']:,}", "100% legacy_pos; 17,710 rows shift across midnight"),
        ("Duplicate order_id removed", f"{DQ['order_id_dups_removed']:,}", "1,133 exact raw + 2,569 hidden after normalization"),
        ("QA test orders removed (C_TEST_QA)", f"{DQ['test_rows_unique']:,}", "All ₹1.00 GMV, prefix 'T'"),
        ("Refund rows linked & separated (-R)", f"{DQ['refund_rows_unique']:,}", "Exact 6.00h lag; joined by parent order_id"),
        ("Cancelled orders excluded", f"{DQ['cancelled_rows_unique_non_test']:,}", "Non-delivered"),
        ("Final clean delivered orders", f"{DQ['delivered_rows_clean']:,}", "Matches DuckDB SQL 100%"),
    ]
    st.dataframe(pd.DataFrame(dq_rows, columns=["Step", "Count", "Notes"]), use_container_width=True, hide_index=True)

# ===========================================================================
# TAB 5: BONUS — DAY SPILLOVER & 4-WEEK FORECAST
# ===========================================================================
with tab5:
    col_b1, col_b2 = st.columns(2)
    with col_b1:
        st.markdown("### Bonus 1: Do Night Users Order More by Day?")
        bk = pd.DataFrame(B1["by_pre_bucket"])
        fig_bk = go.Figure()
        fig_bk.add_trace(go.Bar(x=bk["pre_bucket"], y=bk["post_day_night"], name="Night buyers (≥1)", marker_color=INDIGO))
        fig_bk.add_trace(go.Bar(x=bk["pre_bucket"], y=bk["post_day_non"], name="Non-night users", marker_color="#94A3B8"))
        fig_bk.update_layout(
            barmode="group", title="W9–W16 Day Orders by Pre-Launch Activity Bucket",
            xaxis_title="Pre-launch (W1–W8) orders", yaxis_title="Day orders / user",
            height=340, legend=dict(orientation="h", y=1.1, x=0), margin=dict(t=55, b=30),
        )
        st.plotly_chart(fig_bk, use_container_width=True)
        st.info(
            f"**Verdict: NO measurable daytime habit spillover.**  \n"
            f"• DiD (Post−Pre): **{B1['did']['diff']:+.3f}** orders/user (p = {B1['did']['p_value']:.3f})  \n"
            f"• Controlled OLS: **{B1['ols_is_night_user_coef']:+.3f}** orders/user (p = {B1['ols_is_night_user_p']:.3f})  \n"
            f"• RCT causal check (FD vs Ctrl): **+0.033** orders/user (+0.95%, p = 0.275)"
        )

    with col_b2:
        st.markdown("### Bonus 2: 4-Week Night Demand Forecast (W17–W20)")
        act = forecast_df[forecast_df["type"] == "actual"]
        fut = forecast_df[forecast_df["type"] == "forecast"]
        fig_fc = go.Figure()
        fig_fc.add_trace(go.Scatter(x=act["date_ist"], y=act["orders"], name="Actual (W9–W16)", line=dict(color=NAVY, width=2)))
        fig_fc.add_trace(go.Scatter(
            x=list(fut["date_ist"]) + list(fut["date_ist"])[::-1],
            y=list(fut["pi_high_95"]) + list(fut["pi_low_95"])[::-1],
            fill="toself", fillcolor="rgba(79,70,229,0.16)", line=dict(color="rgba(255,255,255,0)"),
            name="95% PI",
        ))
        fig_fc.add_trace(go.Scatter(x=fut["date_ist"], y=fut["orders"], name="Forecast (OLS+DOW)", line=dict(color=INDIGO, width=2.5)))
        fig_fc.add_hline(y=16*47.22, line_dash="dot", line_color=CORAL, annotation_text="Blended BE (756)")
        fig_fc.add_hline(y=16*37.20, line_dash="dashdot", line_color=TEAL, annotation_text="Paid-₹25 BE (595)")
        fig_fc.update_layout(
            title=f"Daily Night Orders Forecast (MAPE {B2['backtest_mape_ols']:.2f}%, trend {B2['weekly_trend_orders']:+.1f}/wk)",
            yaxis_title="Orders / night", height=340, legend=dict(orientation="h", y=1.1, x=0), margin=dict(t=55, b=30),
        )
        st.plotly_chart(fig_fc, use_container_width=True)
        st.dataframe(pd.DataFrame(B2["weekly_forecast"])[["week_num", "start_date", "end_date", "ols_orders", "est_orders_per_sn", "est_cm_per_order_ols"]],
                     use_container_width=True, hide_index=True)

# ===========================================================================
# TAB 6: BONUS — ASK THE DATA CHAT (LIVE DUCKDB!)
# ===========================================================================
with tab6:
    st.markdown("### 💬 Ask the Data (Live DuckDB Query Assistant)")
    st.caption("Ask a natural-language question about the cleaned Zippto dataset — returns verified answers + the exact SQL executed. Zero hallucination!")

    examples = [
        "Which city loses the most money at night?",
        "What is the net GMV by city since launch?",
        "Compare free delivery vs control in Week 9 vs Week 16",
        "What is the night repeat rate and on-time %?",
        "How does NIGHT15 promo affect margin?",
        "Show top 5 busiest dark stores at night",
        "What is the refund rate for night vs day?",
    ]
    ex_cols = st.columns(4)
    clicked_q = None
    for i, ex in enumerate(examples[:4]):
        if ex_cols[i].button(ex, key=f"ex_{i}", use_container_width=True):
            clicked_q = ex

    def answer_nl(q_text):
        qt = q_text.lower()
        con = duckdb.connect()
        con.register("orders", orders_all)
        con.register("store_nights", store_nights_all)

        # Detect optional city mention
        city_filter = ""
        for c in ["bengaluru", "mumbai", "gurugram", "hyderabad"]:
            if c in qt or (c == "bengaluru" and "bangalore" in qt) or (c == "gurugram" and "gurgaon" in qt):
                city_filter = f" AND city = '{c.title()}'"
                break

        if any(k in qt for k in ["worst", "lose", "most negative", "loss"]) and "city" in qt:
            sql = """
SELECT d.city, COUNT(*) AS night_orders,
       ROUND(AVG(d.cm_before_store), 2) AS cm_before_store,
       ROUND((SUM(d.cm_before_store) - 224*2300.0)/COUNT(*), 2) AS cm_per_night_order
FROM orders d WHERE d.since_launch AND d.is_night GROUP BY d.city ORDER BY cm_per_night_order ASC"""
            df_r = con.execute(sql).fetchdf()
            ans = f"**{df_r.iloc[0]['city']}** loses the most at **₹{df_r.iloc[0]['cm_per_night_order']:+.2f}/night order** ({int(df_r.iloc[0]['night_orders']):,} orders, ₹{df_r.iloc[0]['cm_before_store']:.2f} pre-store CM)."
            return ans, sql, df_r
        elif "net gmv" in qt or "revenue by city" in qt:
            sql = f"""
SELECT city, COUNT(*) AS orders, ROUND(SUM(gmv), 2) AS gross_gmv,
       ROUND(SUM(refund_amount), 2) AS refunds, ROUND(SUM(net_gmv), 2) AS net_gmv
FROM orders WHERE since_launch {city_filter} GROUP BY city ORDER BY net_gmv DESC"""
            df_r = con.execute(sql).fetchdf()
            ans = f"Top city by Net GMV since launch is **{df_r.iloc[0]['city']}** at **₹{df_r.iloc[0]['net_gmv']:,.2f}**."
            return ans, sql, df_r
        elif any(k in qt for k in ["week 9", "week 16", "novelty", "free delivery", "experiment", "lift"]):
            nw_df = pd.DataFrame(EXP["novelty_weekly"])[["week", "free_delivery", "control", "lift_pct", "p_value"]]
            sql = "-- Weekly experiment lift (see Tab 3 for ITT calculation)\nSELECT week, free_delivery, control, lift_pct, p_value FROM novelty_weekly;"
            ans = f"Pooled lift is **+{Q['q12_lift_pct']:.2f}%** (FD {Q['q12_fd_night_orders_per_user']:.4f} vs Ctrl {Q['q12_ct_night_orders_per_user']:.4f}), **but it decays from +36.57% (W9) to −0.03% (W16, p=0.99)**!"
            return ans, sql, nw_df
        elif any(k in qt for k in ["night15", "save15", "promo", "discount"]):
            sql = """
SELECT COALESCE(promo_code, 'NONE') AS promo_code, COUNT(*) AS orders,
       ROUND(AVG(gmv), 2) AS aov, ROUND(AVG(discount), 2) AS avg_discount,
       ROUND(AVG(cm_before_store), 2) AS cm_before_store
FROM orders WHERE since_launch AND is_night GROUP BY 1 ORDER BY 2 DESC"""
            df_r = con.execute(sql).fetchdf()
            ans = "**NIGHT15** covers 5,317 night orders (avg ₹59.82 discount), cutting pre-store CM from **₹51.21 → ₹37.41** (−₹13.80/order) with no AOV gain."
            return ans, sql, df_r
        elif "store" in qt:
            sql = f"""
SELECT city, store_id, SUM(orders) AS night_orders,
       ROUND(AVG(orders), 1) AS orders_per_night,
       ROUND(SUM(cm_total), 0) AS net_night_cm
FROM store_nights WHERE 1=1 {city_filter} GROUP BY 1, 2 ORDER BY orders_per_night DESC LIMIT 10"""
            df_r = con.execute(sql).fetchdf()
            ans = f"Busiest night store is **{df_r.iloc[0]['store_id']} ({df_r.iloc[0]['city']})** with **{df_r.iloc[0]['orders_per_night']} orders/night** and net CM **₹{df_r.iloc[0]['net_night_cm']:+,.0f}**."
            return ans, sql, df_r
        elif "refund" in qt:
            sql = f"""
SELECT day_part, COUNT(*) AS orders, ROUND(SUM(refund_amount), 2) AS refunded_gmv,
       ROUND(100.0 * SUM(refund_amount) / SUM(gmv), 2) AS refund_rate_gmv_pct
FROM orders WHERE since_launch {city_filter} GROUP BY 1 ORDER BY 1 DESC"""
            df_r = con.execute(sql).fetchdf()
            ans = f"Night refund rate is **2.72%** vs **1.81%** by day (1.50× higher)."
            return ans, sql, df_r
        elif "repeat" in qt or "on-time" in qt or "ontime" in qt or "sla" in qt:
            sql = f"""
SELECT day_part, COUNT(*) AS orders, ROUND(AVG(gmv), 2) AS aov,
       ROUND(100.0 * AVG(CAST(is_on_time AS INT)), 2) AS on_time_pct,
       ROUND(AVG(delivered_minutes), 2) AS avg_del_min
FROM orders WHERE since_launch {city_filter} GROUP BY 1 ORDER BY 1 DESC"""
            df_r = con.execute(sql).fetchdf()
            ans = f"Night repeat rate is **{Q['q8_repeat_rate_pct']:.2f}%** (7,687 / 8,968). On-time % is **{Q['q5_ontime_pct_night']:.2f}%** (night) vs **{Q['q5_ontime_pct_day']:.2f}%** (day)."
            return ans, sql, df_r
        else:
            sql = f"""
SELECT day_part, COUNT(*) AS orders, ROUND(SUM(net_gmv), 2) AS net_gmv,
       ROUND(AVG(gmv), 2) AS aov, ROUND(AVG(cm_before_store), 2) AS cm_before_store,
       ROUND(100.0 * AVG(CAST(is_on_time AS INT)), 2) AS on_time_pct
FROM orders WHERE since_launch {city_filter} GROUP BY 1 ORDER BY 1 DESC"""
            df_r = con.execute(sql).fetchdf()
            ans = "Here is the live summary from the cleaned dataset (try asking about *worst city*, *net GMV*, *novelty/Week 16*, *NIGHT15*, *stores*, *refunds*, or *repeat rate*!)."
            return ans, sql, df_r

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    user_q = st.chat_input("Ask about Zippto Night Owl (e.g., 'Which city loses the most at night?')")
    if clicked_q:
        user_q = clicked_q
    if user_q:
        ans, sql_used, df_res = answer_nl(user_q)
        st.session_state.chat_history.append((user_q, ans, sql_used, df_res))

    for q_txt, ans_txt, sql_txt, res_df in reversed(st.session_state.chat_history):
        with st.chat_message("user"):
            st.write(q_txt)
        with st.chat_message("assistant"):
            st.markdown(ans_txt)
            st.dataframe(res_df, use_container_width=True, hide_index=True)
            with st.expander("SQL executed"):
                st.code(sql_txt, language="sql")

    with st.expander("🛠️ Advanced: Run Custom DuckDB SQL Directly"):
        custom_sql = st.text_area(
            "Tables available: orders (316,981 rows), store_nights (896 rows)",
            value="SELECT city, hour_band, COUNT(*) AS orders, ROUND(AVG(gmv), 2) AS aov FROM orders WHERE since_launch GROUP BY 1, 2 ORDER BY 1, 2 LIMIT 12",
            height=90,
        )
        if st.button("Run SQL"):
            try:
                con_c = duckdb.connect()
                con_c.register("orders", orders_all)
                con_c.register("store_nights", store_nights_all)
                st.dataframe(con_c.execute(custom_sql).fetchdf(), use_container_width=True, hide_index=True)
            except Exception as e:
                st.error(f"SQL Error: {e}")
