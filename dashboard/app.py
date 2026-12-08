# dashboard/app.py
"""
Decision Support Dashboard for:
Machine Learning-Based Bottleneck Prediction and Lean Optimization of a Manufacturing Production Line
Automotive Component Manufacturing Case Study
"""

import sys
import json
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from config import WORKSTATIONS, TAKT_TIME_TARGET, RISK_LEVELS, MODELS_DIR, REPORTS_DIR, PROCESSED_DATA_DIR
from src.ml.predictor import BottleneckPredictor
from src.lean.oee_calculator import calculate_line_oee_summary
from src.lean.vsm_generator import generate_value_stream_map
from src.lean.line_balancer import optimize_workload_rebalancing, compute_line_balance_metrics
from src.lean.what_if_simulator import simulate_lean_interventions

# Set page config
st.set_page_config(
    page_title="SmartLean AI - Bottleneck Prediction & Lean Optimization",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .kpi-card {
        background-color: #F8FAFC;
        border-radius: 10px;
        padding: 16px 20px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .kpi-title {
        font-size: 0.85rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .kpi-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #0F172A;
        margin: 4px 0;
    }
    .badge-normal {
        background-color: #DCFCE7;
        color: #166534;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-medium {
        background-color: #FEF3C7;
        color: #92400E;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-high {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .station-node {
        background: white;
        border: 2px solid #CBD5E1;
        border-radius: 8px;
        padding: 12px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_predictor():
    return BottleneckPredictor()

@st.cache_data
def load_dataset():
    data_path = PROCESSED_DATA_DIR / "engineered_production_features.csv"
    if not data_path.exists():
        from src.data_pipeline import prepare_train_test_data
        prepare_train_test_data()
    df = pd.read_csv(data_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df

# Initialize
predictor = load_predictor()
df_all = load_dataset()

# ==============================================================================
# SIDEBAR CONTROLS
# ==============================================================================
st.sidebar.image("https://img.icons8.com/color/96/conveyor-belt.png", width=64)
st.sidebar.title("SmartLean AI")
st.sidebar.caption("Predictive Bottleneck & Lean Decision Engine")
st.sidebar.markdown("---")

# Filter controls
st.sidebar.subheader("Shop-Floor Controls")
unique_shifts = ["All Shifts", "Shift_1", "Shift_2", "Shift_3"]
selected_shift = st.sidebar.selectbox("Select Shift", unique_shifts, index=0)

takt_time_input = st.sidebar.slider(
    "Target Customer Takt Time (min)",
    min_value=5.0,
    max_value=12.0,
    value=float(TAKT_TIME_TARGET),
    step=0.5
)

# Station selection for deep dive
all_stations = ["All Workstations"] + [s["name"] for s in WORKSTATIONS]
selected_station_filter = st.sidebar.selectbox("Workstation Filter", all_stations, index=0)

st.sidebar.markdown("---")
st.sidebar.info("""
**Case Study Line:**
Automotive Component Line
- Raw Material Prep
- CNC Machining
- Precision Grinding
- Quality Inspection & CMM
- Sub-Assembly
- Packaging & Dispatch
""")

# ==============================================================================
# DATA SLICE & PREDICTIONS
# ==============================================================================
# Filter data
if selected_shift != "All Shifts":
    df_filtered = df_all[df_all["shift"] == selected_shift].copy()
else:
    df_filtered = df_all.copy()

# Grab most recent operational snapshot across all 6 workstations
latest_ts = df_filtered["timestamp"].max()
current_snapshot = df_filtered[df_filtered["timestamp"] == latest_ts].copy()

# Run ML inference
predictions_res = predictor.predict_line_bottleneck(current_snapshot)
station_predictions = predictions_res["station_details"]

# Find line-level bottleneck & stats
critical_station = predictions_res["predicted_bottleneck_station_name"]
critical_prob = predictions_res["probability_pct"]

# OEE and VSM calculations
oee_summary = calculate_line_oee_summary(current_snapshot)
vsm_data = generate_value_stream_map(current_snapshot, customer_demand_units_per_day=240.0)

# Current cycle times dictionary
current_cts = {row["workstation_id"]: row["actual_cycle_time"] for _, row in current_snapshot.iterrows()}
line_balance = compute_line_balance_metrics([current_cts.get(s["id"], s["standard_cycle_time"]) for s in WORKSTATIONS])

# ==============================================================================
# HEADER & TOP ALERT BANNER
# ==============================================================================
st.markdown('<div class="main-header">🏭 Machine Learning-Based Bottleneck Prediction & Lean Optimization</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Industry 4.0 Predictive Decision Support System for Automotive Manufacturing</div>', unsafe_allow_html=True)

# Early Warning Banner
high_risk_stations = [s for s in station_predictions if s["risk_level"] == 2]
if high_risk_stations:
    warn_names = ", ".join([s["workstation_name"] for s in high_risk_stations])
    st.error(f"🚨 **EARLY WARNING (Next 2 Hours):** Potential bottleneck detected at **{warn_names}**! ({critical_prob}% probability). Immediate Lean countermeasure recommended.")
else:
    st.success("✅ **LINE STATUS NORMAL:** All workstations operating within standard buffer and cycle time boundaries.")

# Top KPI Row
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric(label="Line Bottleneck (2h Ahead)", value=critical_station, delta=f"{critical_prob}% Risk", delta_color="inverse")
with col2:
    st.metric(label="Line Throughput", value=f"{60.0 / line_balance['cycle_time_max']:.1f} UPH", delta=f"Takt: {takt_time_input}m")
with col3:
    st.metric(label="Line Overall OEE", value=f"{oee_summary['line_oee_pct']}%", delta=f"{oee_summary['line_oee_pct'] - 85.0:+.1f}% vs Lean Target (85%)")
with col4:
    st.metric(label="Line Efficiency (Balancing)", value=f"{line_balance['line_efficiency_pct']}%", delta=f"Delay: {line_balance['balance_delay_pct']}%", delta_color="inverse")
with col5:
    st.metric(label="Production Lead Time", value=f"{vsm_data['production_lead_time_hours']:.1f} hrs", delta=f"WIP: {vsm_data['total_wip_units']} units")

st.markdown("---")

# ==============================================================================
# TABS INTERFACE
# ==============================================================================
tabs = st.tabs([
    "🏭 Live Digital Twin",
    "🤖 ML Bottleneck Predictor",
    "📐 Lean VSM & Line Balancing",
    "⚙️ OEE & Six Big Losses",
    "💡 Prescriptive Kaizen & What-If",
    "📊 Benchmarks & Diagnostics"
])

# ------------------------------------------------------------------------------
# TAB 1: LIVE DIGITAL TWIN
# ------------------------------------------------------------------------------
with tabs[0]:
    st.subheader("Interactive Shop-Floor Line Topology")
    st.caption("Real-time physical flow of automotive components across workstations with queue buffers and risk state.")
    
    # Visual Flow Cards
    flow_cols = st.columns(len(WORKSTATIONS))
    for i, s in enumerate(WORKSTATIONS):
        s_id = s["id"]
        st_pred = next((p for p in station_predictions if p["workstation_id"] == s_id), None)
        
        with flow_cols[i]:
            risk_class = st_pred["risk_level"] if st_pred else 0
            border_color = "#EF4444" if risk_class == 2 else ("#F59E0B" if risk_class == 1 else "#10B981")
            bg_color = "#FEF2F2" if risk_class == 2 else ("#FFFBEB" if risk_class == 1 else "#F0FDF4")
            
            st.markdown(f"""
            <div style="border: 2px solid {border_color}; background-color: {bg_color}; border-radius: 8px; padding: 10px; min-height: 160px; text-align: center;">
                <div style="font-size: 0.75rem; color: #64748B; font-weight: 600;">STATION {i+1}</div>
                <div style="font-size: 0.95rem; font-weight: 700; color: #1E293B; height: 38px;">{s['name']}</div>
                <hr style="margin: 6px 0; border: none; border-top: 1px solid #CBD5E1;"/>
                <div style="font-size: 0.8rem; margin: 3px 0;"><b>C/T:</b> {st_pred['current_cycle_time']} min</div>
                <div style="font-size: 0.8rem; margin: 3px 0;"><b>Buffer:</b> {st_pred['buffer_fill_pct']}%</div>
                <div style="font-size: 0.8rem; margin: 3px 0;"><b>Util:</b> {st_pred['machine_utilization_pct']}%</div>
                <div style="margin-top: 6px;">
                    <span style="font-size: 0.75rem; font-weight: 700; padding: 2px 6px; border-radius: 4px; background: {border_color}; color: white;">
                        {st_pred['prediction']}
                    </span>
                </div>
            </div>
            """, unsafe_allow_html=True)
            if i < len(WORKSTATIONS) - 1:
                st.markdown("<div style='text-align: center; color: #94A3B8; font-size: 1.2rem; margin-top: 4px;'>➔ Buffer</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("Current Production Status & Decision Matrix")
    
    # Build Table matching the user's specification:
    # Machine | Current Status | Prediction | Details
    table_rows = []
    for p in station_predictions:
        table_rows.append({
            "Machine / Workstation": p["workstation_name"],
            "Current Status": p["current_status"],
            "ML Prediction (2h)": p["prediction"],
            "Bottleneck Probability": f"{p['p_high']}%",
            "Cycle Time": f"{p['current_cycle_time']} min",
            "Machine Utilization": f"{p['machine_utilization_pct']}%",
            "Buffer Fill": f"{p['buffer_fill_pct']}%",
            "OEE": f"{p['oee_pct']}%",
            "Primary Root Cause": p["root_causes"][0]
        })
    df_table = pd.DataFrame(table_rows)
    st.dataframe(df_table, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# TAB 2: ML BOTTLENECK PREDICTOR & EARLY WARNINGS
# ------------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Machine Learning Early Warning Center")
    st.caption("Supervised Random Forest & XGBoost multi-class classifiers predicting station congestion 2 hours in advance.")
    
    col_p1, col_p2 = st.columns([6, 5])
    
    with col_p1:
        st.markdown("#### 2-Hour Bottleneck Risk Probability Distribution")
        prob_df = pd.DataFrame([
            {
                "Workstation": p["workstation_name"],
                "Normal (%)": p["p_normal"],
                "Medium Risk (%)": p["p_medium"],
                "High Risk (%)": p["p_high"]
            }
            for p in station_predictions
        ])
        fig_prob = px.bar(
            prob_df,
            x="Workstation",
            y=["Normal (%)", "Medium Risk (%)", "High Risk (%)"],
            barmode="stack",
            color_discrete_map={
                "Normal (%)": "#10B981",
                "Medium Risk (%)": "#F59E0B",
                "High Risk (%)": "#EF4444"
            },
            title="Class Probability Breakdown per Workstation"
        )
        fig_prob.update_layout(legend_title="Risk Class", height=380, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_prob, use_container_width=True)
        
    with col_p2:
        st.markdown("#### Cycle Time Trajectory (Current vs 2h Forecast)")
        ct_compare = pd.DataFrame([
            {
                "Workstation": p["workstation_name"],
                "Current C/T": p["current_cycle_time"],
                "2h Forecast C/T": p["forecasted_cycle_time_2h"],
                "Takt Time Target": takt_time_input
            }
            for p in station_predictions
        ])
        fig_ct = go.Figure()
        fig_ct.add_trace(go.Bar(name="Current C/T (min)", x=ct_compare["Workstation"], y=ct_compare["Current C/T"], marker_color="#3B82F6"))
        fig_ct.add_trace(go.Bar(name="2h Forecast C/T (min)", x=ct_compare["Workstation"], y=ct_compare["2h Forecast C/T"], marker_color="#F97316"))
        fig_ct.add_trace(go.Scatter(
            name="Takt Time Target",
            x=ct_compare["Workstation"],
            y=[takt_time_input] * len(ct_compare),
            mode="lines+markers",
            line=dict(color="#DC2626", width=3, dash="dash")
        ))
        fig_ct.update_layout(title="Cycle Time vs Customer Takt Time", height=380, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_ct, use_container_width=True)
        
    st.markdown("---")
    
    # Feature Importance & SHAP
    col_feat1, col_feat2 = st.columns([5, 5])
    with col_feat1:
        st.markdown("#### Top Predictive Drivers (XGBoost Feature Importance)")
        feat_path = MODELS_DIR / "feature_importance.csv"
        if feat_path.exists():
            df_feat = pd.read_csv(feat_path).head(10)
            df_feat["importance_pct"] = df_feat["importance"] * 100.0
            fig_imp = px.bar(
                df_feat.sort_values("importance_pct"),
                x="importance_pct",
                y="feature",
                orientation="h",
                color="importance_pct",
                color_continuous_scale="Viridis",
                labels={"importance_pct": "Relative Importance (%)", "feature": "Operational Parameter"}
            )
            fig_imp.update_layout(height=360, margin=dict(l=20, r=20, t=20, b=20), showlegend=False)
            st.plotly_chart(fig_imp, use_container_width=True)
            
    with col_feat2:
        st.markdown("#### Explainable AI (SHAP Tree Attributions)")
        shap_img = REPORTS_DIR / "shap_summary.png"
        if shap_img.exists():
            st.image(str(shap_img), caption="SHAP summary explaining High-Risk classification drivers", use_container_width=True)
        else:
            st.info("Run `python src/ml/evaluate.py` to generate the SHAP plot.")

# ------------------------------------------------------------------------------
# TAB 3: LEAN VSM & LINE BALANCING
# ------------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Lean Value Stream Mapping (VSM)")
    st.caption("Visualizing process delays, inventory accumulation, and Value-Added vs Non-Value-Added operational ratio.")
    
    vsm_col1, vsm_col2, vsm_col3, vsm_col4 = st.columns(4)
    vsm_col1.metric("Customer Takt Time", f"{vsm_data['takt_time_min']} min", "Customer Pace")
    vsm_col2.metric("Total Value-Added (VA) Time", f"{vsm_data['total_va_time_min']:.1f} min", "Processing Sum")
    vsm_col3.metric("Total Lead Time (PLT)", f"{vsm_data['production_lead_time_hours']:.1f} hrs", f"Waiting: {vsm_data['total_nva_time_min']:.0f}m")
    vsm_col4.metric("Value-Added Ratio (VAR)", f"{vsm_data['value_added_ratio_pct']}%", "Lean Goal > 5%")
    
    # VSM Ladder Timeline
    vsm_df = pd.DataFrame(vsm_data["nodes"])
    fig_vsm = go.Figure()
    fig_vsm.add_trace(go.Bar(
        name="Value-Added Processing Time (min)",
        x=vsm_df["workstation_name"],
        y=vsm_df["cycle_time_min"],
        marker_color="#10B981"
    ))
    fig_vsm.add_trace(go.Bar(
        name="Buffer Waiting Time / NVA (min)",
        x=vsm_df["workstation_name"],
        y=vsm_df["buffer_lead_time_min"],
        marker_color="#F87171"
    ))
    fig_vsm.add_trace(go.Scatter(
        name="Takt Time Boundary",
        x=vsm_df["workstation_name"],
        y=[takt_time_input] * len(vsm_df),
        mode="lines",
        line=dict(color="#1E293B", width=2.5, dash="dash")
    ))
    fig_vsm.update_layout(barmode="group", title="VSM Timeline Ladder (VA Cycle Time vs Non-Value-Added Buffer Delay)", height=380)
    st.plotly_chart(fig_vsm, use_container_width=True)
    
    st.markdown("---")
    st.subheader("Line Balancing & Workload Leveling Optimization")
    
    opt_col1, opt_col2 = st.columns([6, 5])
    rebal_res = optimize_workload_rebalancing(current_cts, target_takt_time=takt_time_input)
    
    with opt_col1:
        st.markdown("#### Workload Redistribution (Before vs After Optimization)")
        comp_df = pd.DataFrame(rebal_res["station_comparisons"])
        fig_bal = go.Figure()
        fig_bal.add_trace(go.Bar(name="Before Rebalancing", x=comp_df["workstation_name"], y=comp_df["cycle_time_before"], marker_color="#94A3B8"))
        fig_bal.add_trace(go.Bar(name="After Lean Rebalancing", x=comp_df["workstation_name"], y=comp_df["cycle_time_after"], marker_color="#3B82F6"))
        fig_bal.add_trace(go.Scatter(
            name="Takt Time Target",
            x=comp_df["workstation_name"],
            y=[takt_time_input] * len(comp_df),
            mode="lines",
            line=dict(color="#DC2626", width=2, dash="dash")
        ))
        fig_bal.update_layout(barmode="group", height=350, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_bal, use_container_width=True)
        
    with opt_col2:
        st.markdown("#### Balancing Impact Metrics")
        b_met = rebal_res["before_metrics"]
        a_met = rebal_res["after_metrics"]
        
        st.markdown(f"""
        - **Line Efficiency:** `{b_met['line_efficiency_pct']}%` ➔ **`{a_met['line_efficiency_pct']}%`** (+{rebal_res['efficiency_improvement_pts']} pts)
        - **Balance Delay:** `{b_met['balance_delay_pct']}%` ➔ **`{a_met['balance_delay_pct']}%`**
        - **Smoothness Index (SI):** `{b_met['smoothness_index']}` ➔ **`{a_met['smoothness_index']}`**
        - **Line Throughput:** `{rebal_res['throughput_units_per_hour_before']} UPH` ➔ **`{rebal_res['throughput_units_per_hour_after']} UPH`** (**+{rebal_res['throughput_gain_pct']}%**)
        """)
        
        st.markdown("#### Prescribed Task Transfers:")
        for t in rebal_res["transfers"]:
            st.info(f"🔄 **{t['from_station']} ➔ {t['to_station']} (-{t['work_content_min']} min):** {t['action']}")

# ------------------------------------------------------------------------------
# TAB 4: OEE & SIX BIG LOSSES
# ------------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Overall Equipment Effectiveness (OEE) & Six Big Losses")
    st.caption("Measuring Availability, Performance, and Quality against the World-Class Lean target (85%).")
    
    oee_col1, oee_col2, oee_col3, oee_col4 = st.columns(4)
    oee_col1.metric("Line Availability (A)", f"{oee_summary['line_availability_pct']}%", "Target: ≥90%")
    oee_col2.metric("Line Performance (P)", f"{oee_summary['line_performance_pct']}%", "Target: ≥95%")
    oee_col3.metric("Line Quality Rate (Q)", f"{oee_summary['line_quality_pct']}%", "Target: ≥99%")
    oee_col4.metric("Line Overall OEE", f"{oee_summary['line_oee_pct']}%", "Target: ≥85%")
    
    st_oee_df = pd.DataFrame(oee_summary["stations"])
    
    fig_oee = go.Figure()
    fig_oee.add_trace(go.Bar(name="Availability %", x=st_oee_df["workstation_name"], y=st_oee_df["availability_pct"], marker_color="#60A5FA"))
    fig_oee.add_trace(go.Bar(name="Performance %", x=st_oee_df["workstation_name"], y=st_oee_df["performance_pct"], marker_color="#34D399"))
    fig_oee.add_trace(go.Bar(name="Quality %", x=st_oee_df["workstation_name"], y=st_oee_df["quality_pct"], marker_color="#A78BFA"))
    fig_oee.add_trace(go.Scatter(
        name="Overall OEE %",
        x=st_oee_df["workstation_name"],
        y=st_oee_df["oee_pct"],
        mode="lines+markers",
        line=dict(color="#DC2626", width=3)
    ))
    fig_oee.update_layout(barmode="group", height=400, title="Station-wise OEE Component Breakdown")
    st.plotly_chart(fig_oee, use_container_width=True)
    
    st.markdown("#### Six Big Losses Quantification per Workstation")
    losses_data = []
    for st_item in oee_summary["stations"]:
        loss = st_item["six_big_losses"]
        losses_data.append({
            "Workstation": st_item["workstation_name"],
            "Breakdowns / Failures (min)": loss["equipment_failure_min"],
            "Setup & Changeover (min)": loss["setup_and_adjustments_min"],
            "Speed Loss & Micro-Stops (min)": loss["speed_loss_and_minor_stops_min"],
            "Quality Defect Loss (min)": loss["quality_defects_min"]
        })
    df_losses = pd.DataFrame(losses_data)
    fig_loss = px.bar(
        df_losses,
        x="Workstation",
        y=["Breakdowns / Failures (min)", "Setup & Changeover (min)", "Speed Loss & Micro-Stops (min)", "Quality Defect Loss (min)"],
        title="Manufacturing Production Time Losses by Category",
        barmode="stack"
    )
    st.plotly_chart(fig_loss, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 5: PRESCRIPTIVE KAIZEN & WHAT-IF SIMULATOR
# ------------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Prescriptive Kaizen Action Recommendations")
    st.caption("AI-driven prescriptive countermeasures mapped to classic Lean Manufacturing toolsets.")
    
    # Show Kaizen cards
    for p in station_predictions:
        with st.expander(f"📍 {p['workstation_name']} — Status: {p['prediction']} (Risk: {p['p_high']}%)", expanded=(p["risk_level"] >= 1)):
            recs = p["kaizen_recommendations"]
            for r in recs:
                p_color = "#DC2626" if r["priority"] == "CRITICAL" else ("#D97706" if r["priority"] == "HIGH" else "#2563EB")
                st.markdown(f"""
                <div style="border-left: 4px solid {p_color}; padding: 8px 14px; background: #F8FAFC; border-radius: 4px; margin-bottom: 8px;">
                    <div style="font-size: 0.85rem; font-weight: 700; color: {p_color};">[{r['priority']}] {r['lean_tool']} — {r['category']}</div>
                    <div style="font-size: 0.9rem; margin-top: 3px;"><b>Problem:</b> {r['diagnosis']}</div>
                    <div style="font-size: 0.9rem; margin-top: 3px;"><b>Prescribed Action:</b> {r['action']}</div>
                    <div style="font-size: 0.85rem; color: #059669; margin-top: 3px;"><b>Expected Impact:</b> {r['expected_impact']}</div>
                </div>
                """, unsafe_allow_html=True)
                
    st.markdown("---")
    st.subheader("Interactive What-If Lean Scenario Simulator")
    st.caption("Simulate the shop-floor throughput, WIP, and financial benefits of Lean interventions before physical rollout.")
    
    sim_col1, sim_col2 = st.columns([4, 6])
    
    with sim_col1:
        st.markdown("#### Configure Lean Interventions")
        sim_insp_ct = st.slider("Inspection Cycle Time Reduction (%)", 0, 40, 20, 5) / 100.0
        sim_cnc_ct = st.slider("CNC Machining Cycle Time Reduction (%)", 0, 40, 15, 5) / 100.0
        sim_cnc_dt = st.slider("CNC Downtime Reduction via TPM (%)", 0, 60, 40, 10) / 100.0
        sim_extra_ops = st.selectbox("Add Assistant Operator to Inspection?", [0, 1, 2], index=1)
        sim_unit_val = st.number_input("Component Value ($/unit)", min_value=10.0, max_value=500.0, value=85.0, step=5.0)
        
    with sim_col2:
        st.markdown("#### Projected Simulation Results")
        sim_res = simulate_lean_interventions(
            baseline_cycle_times=current_cts,
            baseline_downtimes={s["id"]: 20.0 for s in WORKSTATIONS},
            cycle_time_reductions={"ST4_INSPECTION": sim_insp_ct, "ST2_CNC_MACHINING": sim_cnc_ct},
            downtime_reductions={"ST2_CNC_MACHINING": sim_cnc_dt},
            added_operators={"ST4_INSPECTION": sim_extra_ops},
            unit_revenue_usd=sim_unit_val
        )
        
        r1, r2, r3 = st.columns(3)
        r1.metric("Shift Output", f"{sim_res['improved_shift_output_units']} units", f"+{sim_res['output_gain_units']} units (+{sim_res['output_gain_pct']}%)")
        r2.metric("Revenue Gain / Shift", f"${sim_res['revenue_gain_per_shift_usd']:,.0f}", "Per 8h shift")
        r3.metric("Annual Added Value", f"${sim_res['annual_revenue_gain_usd']:,.0f}", "3 shifts × 300 days")
        
        st.markdown(f"""
        - **Baseline Bottleneck:** `{sim_res['baseline_bottleneck']}` ➔ **New Bottleneck:** `{sim_res['improved_bottleneck']}`
        - **Work-In-Progress (WIP) Reduction:** **`-{sim_res['wip_reduction_pct']}%`**
        - **Line Efficiency:** `{sim_res['line_efficiency_before_pct']:.1f}%` ➔ **`{sim_res['line_efficiency_after_pct']:.1f}%`**
        """)
        
        sim_df = pd.DataFrame(sim_res["stations_comparison"])
        st.dataframe(sim_df[["workstation_name", "cycle_time_baseline", "cycle_time_improved", "capacity_baseline_units", "capacity_improved_units"]], hide_index=True)

# ------------------------------------------------------------------------------
# TAB 6: BENCHMARKS & DIAGNOSTICS
# ------------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Model Performance & Diagnostics")
    
    meta_path = MODELS_DIR / "model_metadata.json"
    if meta_path.exists():
        with open(meta_path, "r") as f:
            meta = json.load(f)
            
        m1, m2 = st.columns(2)
        with m1:
            st.markdown("#### Random Forest Classifier Metrics")
            st.json(meta["metrics"]["random_forest"])
        with m2:
            st.markdown("#### XGBoost Classifier Metrics")
            st.json(meta["metrics"]["xgboost"])
            
    cm_path = REPORTS_DIR / "confusion_matrix.png"
    if cm_path.exists():
        st.image(str(cm_path), caption="Confusion Matrices across Risk Classes (Normal, Medium Risk, High Risk)", use_container_width=True)
        
    st.markdown("---")
    st.subheader("Raw Operational Logs Explorer")
    st.dataframe(df_filtered.head(50), use_container_width=True)
    
    csv = df_filtered.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Production Logs CSV",
        data=csv,
        file_name='automotive_production_logs.csv',
        mime='text/csv'
    )

# Footer
st.markdown("---")
st.caption("SmartLean AI • Machine Learning-Based Bottleneck Prediction and Lean Optimization • Mechanical & Industrial Engineering Capstone")

