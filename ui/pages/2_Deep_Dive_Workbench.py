import sys
import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import folium
from streamlit_folium import st_folium
import yaml
import json
from datetime import datetime

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from data.database import query_df, engine, AnalystFeedbackLedger, SessionLocal
from engine import ProcurementOptimizer, BiophysicalDecayKinetics, AnomalyDetector, VarianceDecomposition
from engine.models import XGBoostForecastingEngine, iTransformerDeepLearningEngine
from agent import run_hyperopt_pipeline, telemetry_middleware
from ui.styles import get_custom_css

st.set_page_config(page_title="Deep Dive Workbench | Hyperopt", page_icon="🔬", layout="wide")
st.markdown(get_custom_css(), unsafe_allow_html=True)

# Load Semantic Contract
contract_path = os.path.join(ROOT_DIR, "data", "contracts", "semantic_contract.yaml")
with open(contract_path, "r", encoding="utf-8") as f:
    semantic_contract = yaml.safe_load(f)

persona = st.session_state.get("active_persona", "CEO")
commodity = st.session_state.get("selected_commodity", "Tomato")
origin = st.session_state.get("selected_origin", "Nashik")

st.markdown(f"""
<div class='hyperopt-header'>
    <h2>Deep-Dive Workbench: Quantitative Modeling & Explainability</h2>
    <p style='margin-bottom:0px; opacity:0.9;'>
        Role: <b>{persona}</b> | Commodity: <b>{commodity}</b> | Origin Mandi: <b>{origin}</b>
    </p>
</div>
""", unsafe_allow_html=True)

# Top Dynamic Filter Bar
f_col1, f_col2, f_col3 = st.columns(3)
with f_col1:
    selected_comm = st.selectbox("Commodity", ["Tomato", "Onion", "Potato", "Green Chilli", "Garlic", "Ginger"], index=["Tomato", "Onion", "Potato", "Green Chilli", "Garlic", "Ginger"].index(commodity))
with f_col2:
    selected_orig = st.selectbox("Origin APMC Mandi", ["Nashik", "Lasalgaon", "Pimpalgaon", "Kolar"], index=["Nashik", "Lasalgaon", "Pimpalgaon", "Kolar"].index(origin) if origin in ["Nashik", "Lasalgaon", "Pimpalgaon", "Kolar"] else 0)
with f_col3:
    all_dests = ["Azadpur Delhi", "Vashi Mumbai", "Bangalore", "Chennai", "Kolkata"]
    selected_dests = st.multiselect("Destination Hubs", all_dests, default=["Azadpur Delhi", "Vashi Mumbai"])

# Fetch Data
df_mandi_orig = query_df(f"SELECT * FROM mandi_spot_ledger WHERE commodity='{selected_comm}' AND mandi='{selected_orig}' ORDER BY date DESC LIMIT 180")
df_weather = query_df("SELECT * FROM macro_weather_ledger WHERE region='Maharashtra' ORDER BY date DESC LIMIT 180")
df_telemetry = query_df(f"SELECT * FROM cold_chain_telemetry WHERE commodity='{selected_comm}' AND origin_mandi='{selected_orig}' ORDER BY date DESC LIMIT 180")
df_export = query_df(f"SELECT * FROM export_maritime_ledger WHERE commodity='{selected_comm}' ORDER BY date DESC LIMIT 30")

# Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🗺️ Geospatial Arbitrage Map",
    "📈 XGBoost & SHAP Attribution",
    "🧠 PyTorch iTransformer Engine",
    "❄️ Temporal vs Spatial Arbitrage Matrix",
    "🛡️ Agentic Action & Lineage Center"
])

# ---------------------------------------------------------
# TAB 1: GEOSPATIAL ARBITRAGE MAP
# ---------------------------------------------------------
with tab1:
    st.markdown("### 🗺️ **Geospatial Arbitrage Network & Corridor Margins**")
    
    m_col1, m_col2 = st.columns([3, 1])
    
    # Mandi Geo Coordinates
    MANDI_COORDS = {
        'Nashik': [19.9975, 73.7898],
        'Lasalgaon': [20.1462, 74.2285],
        'Pimpalgaon': [20.1718, 73.9856],
        'Kolar': [13.1367, 78.1291],
        'Azadpur Delhi': [28.7041, 77.1025],
        'Vashi Mumbai': [19.0760, 72.8777],
        'Bangalore': [12.9716, 77.5946],
        'Chennai': [13.0827, 80.2707],
        'Kolkata': [22.5726, 88.3639],
        'Nhava Sheva': [18.9499, 72.9515],
        'Dubai - Al Aweer': [25.2048, 55.2708]
    }
    
    with m_col1:
        # Create Folium Map centered on India
        india_map = folium.Map(location=[21.5, 78.5], zoom_start=5, tiles="CartoDB positron")
        
        # Origin Marker
        orig_coord = MANDI_COORDS.get(selected_orig, [19.9975, 73.7898])
        folium.Marker(
            location=orig_coord,
            popup=f"<b>ORIGIN MANDI:</b> {selected_orig}<br>Commodity: {selected_comm}",
            tooltip=f"Origin: {selected_orig}",
            icon=folium.Icon(color="blue", icon="home")
        ).add_to(india_map)
        
        # Add Destination Nodes & Corridors
        for dest in (selected_dests if selected_dests else all_dests):
            if dest in MANDI_COORDS:
                dest_coord = MANDI_COORDS[dest]
                # Query dest price
                p_df = query_df(f"SELECT modal_price FROM mandi_spot_ledger WHERE commodity='{selected_comm}' AND mandi='{dest}' ORDER BY date DESC LIMIT 1")
                d_price = float(p_df.iloc[0]['modal_price']) if not p_df.empty else 2500.0
                o_price = float(df_mandi_orig.iloc[0]['modal_price']) if not df_mandi_orig.empty else 1800.0
                
                spread = d_price - o_price - 320.0
                line_color = "#10B981" if spread > 400 else ("#F59E0B" if spread > 0 else "#EF4444")
                
                # Corridor line
                folium.PolyLine(
                    locations=[orig_coord, dest_coord],
                    color=line_color,
                    weight=4,
                    opacity=0.8,
                    tooltip=f"Corridor: {selected_orig} ➔ {dest} | Spread: ₹{spread:.1f}/Qtl"
                ).add_to(india_map)
                
                # Destination Circle
                folium.CircleMarker(
                    location=dest_coord,
                    radius=8,
                    color=line_color,
                    fill=True,
                    fill_color=line_color,
                    fill_opacity=0.7,
                    popup=f"<b>{dest}</b><br>Wholesale Price: ₹{d_price:.1f}/Qtl<br>Spread: ₹{spread:.1f}/Qtl"
                ).add_to(india_map)
                
        st_folium(india_map, width=850, height=480)
        
    with m_col2:
        st.markdown("#### 🚢 **Export Gateway Dock**")
        st.caption("International Maritime Terminals (JNPT / Mundra)")
        if not df_export.empty:
            for _, ex_row in df_export.head(3).iterrows():
                hub_name = ex_row['destination_hub']
                cif_p = ex_row['cif_price']
                fob_p = ex_row['fob_port_price']
                margin = ex_row['export_margin_inr_mt']
                st.markdown(f"""
                <div style='background:#F1F5F9; padding:12px; border-radius:8px; margin-bottom:10px; border-left:4px solid #3B82F6;'>
                    <b>{hub_name}</b><br>
                    <small>CIF: ₹{cif_p:.0f}/Qtl | FOB: ₹{fob_p:.0f}/Qtl</small><br>
                    <span style='color:{"#15803D" if margin > 0 else "#B91C1C"}; font-weight:700;'>
                        Net Margin: ₹{margin:,.0f} / MT
                    </span>
                </div>
                """, unsafe_allow_html=True)

# ---------------------------------------------------------
# TAB 2: XGBOOST FORECAST & SHAP ATTRIBUTION
# ---------------------------------------------------------
with tab2:
    st.markdown("### 📈 **XGBoost 30-Day Forward Price Forecast & SHAP Attribution**")
    
    with st.spinner("Training XGBoost with Optuna and computing SHAP TreeExplainer values..."):
        xgb_engine = XGBoostForecastingEngine(selected_comm, selected_orig)
        df_feat = xgb_engine.prepare_features(df_mandi_orig, df_weather)
        xgb_metrics = xgb_engine.train_and_tune(df_feat, n_trials=5)
        xgb_fc = xgb_engine.forecast_30_days(df_feat)
        shap_exp = xgb_engine.explain_latest_prediction(df_feat)
        
    st.caption(f"Model Optimization Status: Optuna Convergence | R²: {xgb_metrics['r2']} | RMSE: ₹{xgb_metrics['rmse']}/Qtl")
    
    # 30-Day Forecast Plot
    fig_fc = go.Figure()
    # Historical
    hist_dates = df_mandi_orig['date'].head(45).tolist()[::-1]
    hist_prices = df_mandi_orig['modal_price'].head(45).tolist()[::-1]
    fig_fc.add_trace(go.Scatter(x=hist_dates, y=hist_prices, name="Historical Modal Price", line=dict(color="#1E293B", width=2.5)))
    
    # Forecast
    fc_dates = xgb_fc['forecast_dates']
    fc_prices = xgb_fc['forecast_prices']
    fig_fc.add_trace(go.Scatter(x=fc_dates, y=fc_prices, name="XGBoost 30-Day Forecast", line=dict(color="#3B82F6", width=3, dash="dash")))
    
    # 95% Confidence Interval Band
    fig_fc.add_trace(go.Scatter(
        x=fc_dates + fc_dates[::-1],
        y=xgb_fc['ci_95_upper'] + xgb_fc['ci_95_lower'][::-1],
        fill='toself',
        fillcolor='rgba(59, 130, 246, 0.15)',
        line=dict(color='rgba(255,255,255,0)'),
        hoverinfo="skip",
        name="95% Confidence Band"
    ))
    
    fig_fc.update_layout(title="30-Day Autoregressive Price Trajectory (₹/Qtl)", xaxis_title="Date", yaxis_title="Price (₹/Qtl)", height=380, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_fc, use_container_width=True)
    
    # SHAP Rupee Waterfall & PFI
    s_col1, s_col2 = st.columns(2)
    with s_col1:
        st.markdown("#### 💧 **SHAP Rupee Driver Attribution (₹/Qtl)**")
        top_shap = shap_exp['top_attributions'][:6]
        feat_labels = [s['feature'] for s in top_shap]
        shap_vals = [s['shap_attribution_inr'] for s in top_shap]
        colors = ['#10B981' if v >= 0 else '#EF4444' for v in shap_vals]
        
        fig_waterfall = go.Figure(go.Bar(
            x=shap_vals,
            y=feat_labels,
            orientation='h',
            marker=dict(color=colors)
        ))
        fig_waterfall.update_layout(title="Feature Rupee Contribution to Forecast", xaxis_title="SHAP Impact (₹/Qtl)", height=320, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_waterfall, use_container_width=True)
        
    with s_col2:
        st.markdown("#### 📊 **Permutation Feature Importance (PFI)**")
        pfi_list = shap_exp['permutation_importance'][:6]
        fig_pfi = px.bar(
            pfi_list,
            x='importance_score',
            y='feature',
            orientation='h',
            title="Global Permutation Feature Importance",
            labels={'importance_score': 'PFI Score', 'feature': 'Feature'},
            color_discrete_sequence=['#6366F1']
        )
        fig_pfi.update_layout(height=320, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_pfi, use_container_width=True)

# ---------------------------------------------------------
# TAB 3: iTRANSFORMER DEEP LEARNING ENGINE
# ---------------------------------------------------------
with tab3:
    st.markdown("### 🧠 **PyTorch iTransformer: Inverted Variate Self-Attention**")
    
    with st.spinner("Executing PyTorch iTransformer with Multi-Head Variate Attention..."):
        itr_engine = iTransformerDeepLearningEngine(selected_comm, selected_orig, lookback_len=30, forecast_len=30)
        data_matrix = itr_engine.prepare_multivariate_dataset(df_mandi_orig, df_weather)
        train_res = itr_engine.train(data_matrix, epochs=15)
        itr_res = itr_engine.forecast_and_explain(data_matrix)
        
    st.caption(f"PyTorch Architecture: Inverted Variate Tokens | d_model=64 | 4 Heads | Final Loss: {train_res['final_loss']}")
    
    it_col1, it_col2 = st.columns(2)
    with it_col1:
        st.markdown("#### 🔀 **Cross-Variate Self-Attention Heatmap**")
        attn_mat = np.array(itr_res['full_attention_matrix'])
        v_names = itr_res['variate_names']
        
        fig_attn = px.imshow(
            attn_mat,
            x=v_names,
            y=v_names,
            color_continuous_scale="Blues",
            title="Variate Multi-Head Attention Map"
        )
        fig_attn.update_layout(height=340, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_attn, use_container_width=True)
        
    with it_col2:
        st.markdown("#### ⚡ **Exogenous Channel Permutation Sensitivity**")
        sens_dict = itr_res['channel_sensitivity_inr']
        fig_sens = px.bar(
            x=list(sens_dict.keys()),
            y=list(sens_dict.values()),
            labels={'x': 'Exogenous Channel', 'y': 'MAE Impact (₹/Qtl)'},
            title="Channel Sensitivity: Forecast Drift upon Shuffling",
            color_discrete_sequence=['#EC4899']
        )
        fig_sens.update_layout(height=340, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_sens, use_container_width=True)

# ---------------------------------------------------------
# TAB 4: TEMPORAL VS SPATIAL ARBITRAGE MATRIX
# ---------------------------------------------------------
with tab4:
    st.markdown("### ❄️ **Temporal Storage vs. Spatial Arbitrage Decision Matrix**")
    
    t_c1, t_c2, t_c3 = st.columns(3)
    with t_c1:
        holding_days = st.slider("Holding Duration (τ Days)", 1, 30, 12)
    with t_c2:
        daily_storage_cost_mt = st.slider("Daily Cold Storage Energy (₹/MT/Day)", 50.0, 350.0, 140.0)
    with t_c3:
        storage_temp_c = st.slider("Cold Storage Temp (°C)", 0.0, 20.0, 12.0)
        
    # Biophysical decay over tau days
    dk = BiophysicalDecayKinetics(selected_comm)
    decay_res = dk.compute_storage_decay(storage_temp_c, 85.0, float(holding_days))
    spoil_pct_tau = decay_res['spoilage_loss_pct']
    
    current_spot_qtl = float(df_mandi_orig.iloc[0]['modal_price']) if not df_mandi_orig.empty else 1800.0
    forecasted_price_tau_qtl = xgb_fc['forecast_prices'][min(holding_days - 1, 29)]
    
    # Calculate TAS and SAS
    # TAS = P_hat_tau - P_0 - (tau * Daily_Storage_Qtl) - (Spoilage_tau * P_hat_tau)
    daily_storage_cost_qtl = daily_storage_cost_mt / 10.0
    temporal_storage_cost_qtl = holding_days * daily_storage_cost_qtl
    temporal_decay_loss_qtl = (spoil_pct_tau / 100.0) * forecasted_price_tau_qtl
    tas_qtl = forecasted_price_tau_qtl - current_spot_qtl - temporal_storage_cost_qtl - temporal_decay_loss_qtl
    
    # Spatial spread SAS
    metro_dest_price = float(query_df(f"SELECT modal_price FROM mandi_spot_ledger WHERE commodity='{selected_comm}' AND mandi='Azadpur Delhi' ORDER BY date DESC LIMIT 1").iloc[0]['modal_price'])
    sas_qtl = metro_dest_price - current_spot_qtl - 320.0
    
    # Strategy Indicator Banner
    if tas_qtl > sas_qtl:
        st.success(f"🏆 **OPTIMAL STRATEGY: TEMPORAL COLD STORAGE ARBITRAGE (TAS > SAS)**\n\nTemporal Arbitrage Spread (₹{tas_qtl:.1f}/Qtl) exceeds Spatial Spread (₹{sas_qtl:.1f}/Qtl). Holding for {holding_days} days yields +₹{(tas_qtl - sas_qtl)*10.0:,.0f}/MT higher net profit after storage energy and Arrhenius decay write-downs.")
    else:
        st.warning(f"🚚 **OPTIMAL STRATEGY: IMMEDIATE SPATIAL INTERSTATE TRANSIT (SAS > TAS)**\n\nSpatial Arbitrage Spread (₹{sas_qtl:.1f}/Qtl) exceeds Temporal Spread (₹{tas_qtl:.1f}/Qtl). Immediate transit to Azadpur Delhi avoids holding capital lockup and thermal degradation.")
        
    # Curve comparison
    sim_curve = dk.simulate_decay_curve(storage_temp_c, 85.0, max_days=30)
    curve_df = pd.DataFrame(sim_curve)
    curve_df['Forecast_Appreciation_INR_MT'] = [(xgb_fc['forecast_prices'][d-1] - current_spot_qtl) * 10.0 for d in curve_df['day']]
    curve_df['Cumulative_Storage_Cost_INR_MT'] = [d * daily_storage_cost_mt for d in curve_df['day']]
    curve_df['Biophysical_Spoilage_Loss_INR_MT'] = [(row['spoilage_pct'] / 100.0) * xgb_fc['forecast_prices'][int(row['day'])-1] * 10.0 for _, row in curve_df.iterrows()]
    curve_df['Net_Temporal_Gain_INR_MT'] = curve_df['Forecast_Appreciation_INR_MT'] - curve_df['Cumulative_Storage_Cost_INR_MT'] - curve_df['Biophysical_Spoilage_Loss_INR_MT']
    
    fig_tas = go.Figure()
    fig_tas.add_trace(go.Scatter(x=curve_df['day'], y=curve_df['Net_Temporal_Gain_INR_MT'], name="Net Temporal Gain (TAS per MT)", line=dict(color="#10B981", width=3)))
    fig_tas.add_trace(go.Scatter(x=curve_df['day'], y=[sas_qtl * 10.0] * 30, name="Instant Spatial Spread Baseline (SAS per MT)", line=dict(color="#6366F1", width=2, dash="dash")))
    fig_tas.add_trace(go.Scatter(x=curve_df['day'], y=curve_df['Biophysical_Spoilage_Loss_INR_MT'], name="Arrhenius Spoilage Loss (₹/MT)", line=dict(color="#EF4444", width=1.5, dash="dot")))
    fig_tas.update_layout(title="Temporal Arbitrage Dynamics vs Holding Duration (₹/MT)", xaxis_title="Holding Duration τ (Days)", yaxis_title="Rupees / MT", height=380, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_tas, use_container_width=True)

# ---------------------------------------------------------
# TAB 5: AGENTIC ACTION & LINEAGE CENTER
# ---------------------------------------------------------
with tab5:
    st.markdown("### 🛡️ **Agentic Action, Lineage & Human Learning Loop**")
    
    lin_col1, lin_col2 = st.columns([3, 2])
    with lin_col1:
        st.markdown("#### 📋 **Data Lineage & Semantic Governance**")
        st.markdown("""
        ```mermaid
        graph LR
            A[APMC Spot Ledger] --> C[Variance Decomp & LP]
            B[Cold Chain IoT] --> D[Arrhenius Biophysics]
            C --> E[LangGraph State]
            D --> E
            E --> F[Multi-Agent Jury]
            F --> G[Winning Action Card]
        ```
        """)
        
        # Display Semantic Contract Rules
        st.markdown("##### 📜 Governed Semantic Contract Lineage")
        kpi_defs = semantic_contract.get('kpis', {})
        for k_name, k_info in list(kpi_defs.items())[:3]:
            st.markdown(f"- **{k_info['display_name']}:** `{k_info['formula']}` (Lineage: *{', '.join(k_info['lineage'])}*)")
            
    with lin_col2:
        st.markdown("#### ✍️ **Analyst Feedback & Override Capture**")
        with st.form("feedback_form"):
            user_decision = st.radio("Enterprise Action Verdict", ["ACCEPT RECOMMENDATION", "OVERRIDE DECISION", "REJECT WITH CAUSE"], index=0)
            notes = st.text_area("Analyst Notes / Decision Justification", placeholder="e.g. Approved 70% CA storage holding; rail wagon booking confirmed for remaining 30%...")
            submitted = st.form_submit_button("Record Action in Enterprise Ledger")
            
            if submitted:
                fb_id = f"FB-{datetime.now().strftime('%Y%m%d%H%M%S')}"
                with engine.connect() as conn:
                    conn.execute(
                        AnalystFeedbackLedger.__table__.insert().values(
                            feedback_id=fb_id,
                            timestamp=datetime.now().isoformat(),
                            scenario_id="WORKBENCH-OVERRIDE",
                            user_persona=persona,
                            recommendation_id="ACT-7PT-LIVE",
                            action_taken=user_decision,
                            user_notes=notes,
                            adjusted_parameters=json.dumps({"commodity": selected_comm, "origin": selected_orig, "holding_days": holding_days})
                        )
                    )
                    conn.commit()
                st.success(f"Feedback successfully logged to SQLite ledger! (ID: {fb_id})")

# Telemetry Footer
tel_sum = telemetry_middleware.get_summary()
st.markdown(f"""
<div class='telemetry-footer'>
    <span>⚡ Execution: {tel_sum['total_latency_ms']:.1f}ms | 📊 Tokens: {tel_sum['total_tokens']:,} | 🤖 Calls: {tel_sum['total_calls']}</span>
    <span>💰 Cost: ${tel_sum['total_cost_usd']:.5f} | 👤 Persona: {persona}</span>
</div>
""", unsafe_allow_html=True)
