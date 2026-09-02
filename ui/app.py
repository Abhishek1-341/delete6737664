import sys
import os
import streamlit as st
import pandas as pd
import yaml

# Add root directory to path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from ui.styles import get_custom_css
from agent.telemetry import telemetry_middleware
from data.database import query_df

st.set_page_config(
    page_title="Hyperopt | Agri-Commodity Arbitrage Platform",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(get_custom_css(), unsafe_allow_html=True)

# Load Semantic Contract
contract_path = os.path.join(ROOT_DIR, "data", "contracts", "semantic_contract.yaml")
with open(contract_path, "r", encoding="utf-8") as f:
    semantic_contract = yaml.safe_load(f)

# Sidebar: Enterprise Context & Persona Switcher
st.sidebar.image("https://images.unsplash.com/photo-1595246140625-573b715d11dc?w=400&auto=format&fit=crop&q=80", use_container_width=True)
st.sidebar.markdown("### 🌾 **HYPEROPT ENTERPRISE**")
st.sidebar.caption("Spatial & Temporal Arbitrage Intelligence Engine")
st.sidebar.divider()

# 1. 5-Persona RBAC Switcher
personas = list(semantic_contract["rbac_entitlements"].keys())
selected_persona = st.sidebar.selectbox(
    "👤 **Active Role / Persona**",
    options=personas,
    index=0,
    help="Switches Role-Based Access Control (RBAC) column masking and narrative translation."
)

st.session_state["active_persona"] = selected_persona
persona_info = semantic_contract["rbac_entitlements"][selected_persona]

st.sidebar.markdown(f"<span class='rbac-badge'>Scope: {persona_info['view_scope']}</span>", unsafe_allow_html=True)
if persona_info["masked_columns"]:
    st.sidebar.caption(f"🔒 **Masked Fields:** {', '.join(persona_info['masked_columns'])}")
else:
    st.sidebar.caption("🔓 **Full Unrestricted Enterprise Visibility**")

st.sidebar.divider()

# 2. Global Filters
st.sidebar.markdown("#### 🎯 **Operational Scope**")
commodities = ["Tomato", "Onion", "Potato", "Green Chilli", "Garlic", "Ginger"]
selected_commodity = st.sidebar.selectbox("Commodity", commodities, index=0)
st.session_state["selected_commodity"] = selected_commodity

mandis_df = query_df("SELECT DISTINCT mandi FROM mandi_spot_ledger")
origin_mandis = ["Nashik", "Lasalgaon", "Pimpalgaon", "Kolar"]
selected_origin = st.sidebar.selectbox("Origin APMC Mandi", origin_mandis, index=0)
st.session_state["selected_origin"] = selected_origin

# Sidebar Telemetry Quick Status
st.sidebar.divider()
st.sidebar.markdown("#### ⚡ **System Observability**")
tel_summary = telemetry_middleware.get_summary()
st.sidebar.metric("Agent Model Calls", f"{tel_summary['total_calls']}")
st.sidebar.metric("Total Tokens Processed", f"{tel_summary['total_tokens']:,}")
st.sidebar.metric("Estimated Cost", f"${tel_summary['total_cost_usd']:.5f}")

# Main Welcome / Redirection Banner
st.markdown(f"""
<div class='hyperopt-header'>
    <h2>HYPEROPT: Agri-Commodity Spatial & Temporal Arbitrage Platform</h2>
    <p style='margin-bottom:0px; opacity:0.9;'>
        Dual-Engine Decision System: Deterministic Biophysical Kinetics & Linear Programming Optimization + Multi-Tiered LangGraph Deliberation
    </p>
</div>
""", unsafe_allow_html=True)

st.info("👈 Navigate between **1_Executive_Overview** and **2_Deep_Dive_Workbench** using the sidebar to explore real-time market movements, multi-agent jury consensus, and model attribution.")

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("""
    **🚀 Core Engines:**
    - Non-LLM Scipy Linear Programming
    - Biophysical Modified Arrhenius Decay
    - 3-Sigma SPC Anomaly Detection
    - PVM Margin Variance Decomposition
    """)
with col2:
    st.markdown("""
    **🤖 ML / DL Suites:**
    - XGBoost + Optuna Hyperopt
    - TreeExplainer SHAP exact Rupee attribution
    - PyTorch iTransformer (Variate Attention)
    - 30-Day Forward Forecasts with C.I.
    """)
with col3:
    st.markdown("""
    **⚖️ Multi-Agent Deliberation:**
    - Tier 1: Gemini Flash-Lite (<100ms Gate)
    - Tier 2: Gemini Flash (Jury Debate)
    - Tier 3: Gemini Pro (Executive Judge)
    - 5-Persona RBAC Column-Level Security
    """)

# Telemetry Footer
st.markdown(f"""
<div class='telemetry-footer'>
    <span>⚡ Latency: {tel_summary['total_latency_ms']:.1f}ms | 📊 Total Tokens: {tel_summary['total_tokens']:,} | 🤖 Calls: {tel_summary['total_calls']}</span>
    <span>💰 Est. Cost: ${tel_summary['total_cost_usd']:.5f} | 🛡️ Active Role: {selected_persona}</span>
</div>
""", unsafe_allow_html=True)
