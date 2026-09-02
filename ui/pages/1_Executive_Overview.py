import sys
import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from data.database import query_df
from agent import run_hyperopt_pipeline, telemetry_middleware
from ui.styles import get_custom_css

st.set_page_config(page_title="Executive Overview | Hyperopt", page_icon="📊", layout="wide")
st.markdown(get_custom_css(), unsafe_allow_html=True)

# Retrieve global state or default
persona = st.session_state.get("active_persona", "CEO")
commodity = st.session_state.get("selected_commodity", "Tomato")
origin = st.session_state.get("selected_origin", "Nashik")

st.markdown(f"""
<div class='hyperopt-header'>
    <h2>Executive Overview: Corridor Arbitrage & Consensus Hub</h2>
    <p style='margin-bottom:0px; opacity:0.9;'>
        Active View: <b>{persona}</b> | Commodity: <b>{commodity}</b> | Origin Mandi: <b>{origin}</b>
    </p>
</div>
""", unsafe_allow_html=True)

# 1. Run Pipeline to get fresh state and multi-agent deliberation
with st.spinner("Executing Deterministic Analytics & Multi-Agent Deliberation..."):
    corridor_key = f"{origin}-Azadpur Delhi"
    agent_state = run_hyperopt_pipeline(
        scenario_id="LIVE-EXEC",
        commodity=commodity,
        corridor=corridor_key,
        active_persona=persona
    )

kpis = agent_state.get("deterministic_kpi_summary", {})
decomp = agent_state.get("variance_decomposition", {})
consensus = agent_state.get("judge_consensus", {})
action_card = consensus.get("enterprise_action_card", {})

# 2. Macro KPI Header Cards
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='kpi-title'>Net Realized Margin (NRM)</div>
        <div class='kpi-value'>₹{kpis.get('net_realized_margin_mt', 0):,.0f} <span style='font-size:1rem;'>/ MT</span></div>
        <div class='{"kpi-delta-positive" if decomp.get("pct_change_nrm", 0) >= 0 else "kpi-delta-negative"}'>
            {decomp.get("pct_change_nrm", 0):+.1f}% vs Baseline
        </div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='kpi-title'>Spatial Arbitrage Spread (SAS)</div>
        <div class='kpi-value'>₹{kpis.get('spatial_spread_qtl', 0):,.1f} <span style='font-size:1rem;'>/ Qtl</span></div>
        <div class='kpi-delta-positive'>Wholesale ₹{kpis.get('dest_wholesale_price_qtl', 0):,.0f}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    spoil_pct = kpis.get('transit_spoilage_pct', 3.2)
    st.markdown(f"""
    <div class='metric-card'>
        <div class='kpi-title'>Transit Spoilage Loss</div>
        <div class='kpi-value'>{spoil_pct:.1f}%</div>
        <div class='{"kpi-delta-negative" if spoil_pct > 5.0 else "kpi-delta-positive"}'>
            {"⚠️ Elevated Decay" if spoil_pct > 5.0 else "✅ Controlled"}
        </div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    conf_score = agent_state.get('confidence_score', 0.94)
    st.markdown(f"""
    <div class='metric-card'>
        <div class='kpi-title'>System Confidence</div>
        <div class='kpi-value'>{conf_score*100:.1f}%</div>
        <div class='kpi-delta-positive'>Data Freshness: {agent_state.get('raw_data_freshness', 0.95)*100:.0f}%</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# 3. Anomaly Alert Banner
spc_alerts = agent_state.get("spc_anomalies", [])
if spc_alerts:
    top_alert = spc_alerts[0]
    st.markdown(f"""
    <div class='alert-banner-critical'>
        🚨 <b>STATISTICAL PROCESS CONTROL ALERT [{top_alert['anomaly_status']}]:</b> Material margin deviation detected on <b>{top_alert['corridor']}</b> (Z-Score: {top_alert['z_score']}, WoW Change: {top_alert['wow_change_pct']}%). Primary Causal Driver: <b>{decomp.get('primary_driver', 'N/A')}</b>.
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown(f"""
    <div class='alert-banner-warning'>
        ℹ️ <b>MARKET ADVISORY:</b> All corridors operating within standard 3-Sigma SPC variance bands. Export arbitrage windows active in Gulf Hubs.
    </div>
    """, unsafe_allow_html=True)

# 4. Multi-Agent Jury Deliberation & Consensus Card
st.markdown("### ⚖️ **Multi-Agent Deliberation & Consensus Matrix**")
c_col1, c_col2 = st.columns([1, 2])

with c_col1:
    c_score = consensus.get("consensus_score_pct", 88.0)
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=c_score,
        title={'text': "<b>Jury Consensus Score</b>", 'font': {'size': 18, 'color': '#0F172A'}},
        number={'suffix': "%", 'font': {'size': 32, 'color': '#1E293B'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#94A3B8"},
            'bar': {'color': "#10B981" if c_score >= 80 else "#F59E0B"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "#E2E8F0",
            'steps': [
                {'range': [0, 65], 'color': '#FEE2E2'},
                {'range': [65, 80], 'color': '#FEF3C7'},
                {'range': [80, 100], 'color': '#DCFCE7'}
            ],
            'threshold': {
                'line': {'color': "#EF4444", 'width': 3},
                'thickness': 0.75,
                'value': 65
            }
        }
    ))
    fig_gauge.update_layout(height=240, margin=dict(l=20, r=20, t=30, b=10))
    st.plotly_chart(fig_gauge, use_container_width=True)

with c_col2:
    st.markdown("#### 🗳️ **Jury Voting & Alignment Breakdown**")
    st.markdown(f"**Synthesis:** {consensus.get('jury_alignment', '3 of 3 agents converged on contract preservation and local cold storage holding.')}")
    
    critic = agent_state.get("critic_evaluation", {})
    v_col1, v_col2, v_col3 = st.columns(3)
    with v_col1:
        st.metric("Agent A (Spatial)", f"{critic.get('agent_a_score', 62)}/100", "Aggressive Transit")
    with v_col2:
        st.metric("Agent B (Storage)", f"{critic.get('agent_b_score', 88)}/100", "Cold Storage Hold")
    with v_col3:
        st.metric("Agent C (Contract)", f"{critic.get('agent_c_score', 90)}/100", "Hedging & Bonus")

# Expandable Debate Log
with st.expander("🔍 **View Detailed Multi-Agent Debate Transcript & Critique**", expanded=False):
    t_col1, t_col2 = st.columns(2)
    with t_col1:
        st.markdown("**Agent A (Aggressive Spatial Arbitrageur):**")
        st.json(agent_state.get("agent_a_proposal", {}))
        st.markdown("**Agent B (Risk-Averse Cold Storage Conservator):**")
        st.json(agent_state.get("agent_b_proposal", {}))
    with t_col2:
        st.markdown("**Agent C (Contract Compliance & Hedging):**")
        st.json(agent_state.get("agent_c_proposal", {}))
        st.markdown("**Critic Red-Team Evaluation:**")
        st.json(critic)

# 5. Persona-Specific Narrative Briefing
st.markdown("### 📝 **Persona Operational Briefing**")
st.markdown(f"""
<div class='action-card'>
    {agent_state.get('persona_narrative', '')}
</div>
""", unsafe_allow_html=True)

# 6. Structured Enterprise Action Recommendation Card
if action_card:
    st.markdown("### 🎯 **Recommended Enterprise Action**")
    st.markdown(f"""
    <div style='background:#FFFFFF; border:1px solid #CBD5E1; border-radius:10px; padding:18px;'>
        <table style='width:100%; border-collapse:collapse;'>
            <tr style='border-bottom:1px solid #E2E8F0;'><td style='padding:8px; font-weight:600; width:22%; color:#475569;'>Causal Driver</td><td style='padding:8px; color:#0F172A;'>{action_card.get('Driver', '')}</td></tr>
            <tr style='border-bottom:1px solid #E2E8F0;'><td style='padding:8px; font-weight:600; color:#475569;'>Controllable Lever</td><td style='padding:8px; color:#0F172A;'>{action_card.get('Controllable_Lever', '')}</td></tr>
            <tr style='border-bottom:1px solid #E2E8F0;'><td style='padding:8px; font-weight:600; color:#475569;'>Prescribed Action</td><td style='padding:8px; color:#1E40AF; font-weight:600;'>{action_card.get('Action', '')}</td></tr>
            <tr style='border-bottom:1px solid #E2E8F0;'><td style='padding:8px; font-weight:600; color:#475569;'>Expected Impact</td><td style='padding:8px; color:#15803D; font-weight:600;'>{action_card.get('Expected_Impact', '')}</td></tr>
            <tr style='border-bottom:1px solid #E2E8F0;'><td style='padding:8px; font-weight:600; color:#475569;'>Decision Owner</td><td style='padding:8px; color:#0F172A;'>{action_card.get('Owner', '')}</td></tr>
            <tr style='border-bottom:1px solid #E2E8F0;'><td style='padding:8px; font-weight:600; color:#475569;'>Confidence / Validation</td><td style='padding:8px; color:#0F172A;'>{action_card.get('Confidence', '')}</td></tr>
            <tr><td style='padding:8px; font-weight:600; color:#475569;'>Monitoring Plan</td><td style='padding:8px; color:#0F172A;'>{action_card.get('Monitoring_Plan', '')}</td></tr>
        </table>
    </div>
    """, unsafe_allow_html=True)

# 7. Interactive Corridor Summary Table
st.markdown("### 🛣️ **Active Corridor Network Performance**")
df_telemetry = query_df(f"SELECT origin_mandi, destination_hub, transit_hours, cabin_temp_c, spoilage_loss_pct, total_transit_cost, sensor_health_status FROM cold_chain_telemetry WHERE commodity='{commodity}' ORDER BY date DESC LIMIT 8")
if not df_telemetry.empty:
    df_telemetry['Corridor'] = df_telemetry['origin_mandi'] + " ➔ " + df_telemetry['destination_hub']
    df_display = df_telemetry[['Corridor', 'transit_hours', 'cabin_temp_c', 'spoilage_loss_pct', 'total_transit_cost', 'sensor_health_status']].rename(columns={
        'transit_hours': 'Transit (Hours)',
        'cabin_temp_c': 'Reefer Temp (°C)',
        'spoilage_loss_pct': 'Spoilage (%)',
        'total_transit_cost': 'Freight Cost (₹/MT)',
        'sensor_health_status': 'Telemetry Health'
    })
    st.dataframe(df_display, use_container_width=True, hide_index=True)

# Telemetry Footer
tel_sum = telemetry_middleware.get_summary()
st.markdown(f"""
<div class='telemetry-footer'>
    <span>⚡ Execution: {tel_sum['total_latency_ms']:.1f}ms | 📊 Tokens: {tel_sum['total_tokens']:,} | 🤖 Calls: {tel_sum['total_calls']}</span>
    <span>💰 Cost: ${tel_sum['total_cost_usd']:.5f} | 👤 Persona: {persona}</span>
</div>
""", unsafe_allow_html=True)
