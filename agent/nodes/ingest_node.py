import json
import pandas as pd
from agent.state import HyperoptAgentState
from data.database import query_df
from engine import ProcurementOptimizer, BiophysicalDecayKinetics, AnomalyDetector, VarianceDecomposition

def ingest_state_node(state: HyperoptAgentState) -> HyperoptAgentState:
    """
    IngestStateNode:
    Pulls structured and unstructured data across ledgers, runs non-LLM quantitative engines,
    and populates deterministic facts into the agent state.
    """
    commodity = state.get('commodity', 'Tomato')
    corridor = state.get('corridor', 'Nashik-Azadpur Delhi')
    
    parts = corridor.split('-')
    origin = parts[0] if len(parts) > 0 else 'Nashik'
    dest = parts[1] if len(parts) > 1 else 'Azadpur Delhi'
    
    # 1. Pull Ledgers from SQLite
    df_mandi_origin = query_df(f"SELECT * FROM mandi_spot_ledger WHERE commodity='{commodity}' AND mandi='{origin}' ORDER BY date DESC LIMIT 180")
    df_mandi_dest = query_df(f"SELECT * FROM mandi_spot_ledger WHERE commodity='{commodity}' AND mandi='{dest}' ORDER BY date DESC LIMIT 180")
    df_telemetry = query_df(f"SELECT * FROM cold_chain_telemetry WHERE commodity='{commodity}' AND origin_mandi='{origin}' AND destination_hub='{dest}' ORDER BY date DESC LIMIT 180")
    df_weather = query_df("SELECT * FROM macro_weather_ledger ORDER BY date DESC LIMIT 180")
    df_contracts = query_df(f"SELECT * FROM contract_farming_ledger WHERE commodity='{commodity}' AND cluster_region='{origin}' ORDER BY batch_date DESC LIMIT 30")
    df_news = query_df(f"SELECT * FROM contextual_news_feed WHERE commodity_affected IN ('{commodity}', 'All') OR corridor_affected LIKE '%{origin}%' OR corridor_affected LIKE '%{dest}%' ORDER BY date DESC LIMIT 5")
    df_export = query_df(f"SELECT * FROM export_maritime_ledger WHERE commodity='{commodity}' ORDER BY date DESC LIMIT 30")

    # 2. Compute Deterministic Biophysics (Arrhenius Decay)
    dk = BiophysicalDecayKinetics(commodity)
    latest_tel = df_telemetry.iloc[0] if not df_telemetry.empty else None
    
    if latest_tel is not None:
        cabin_temp = float(latest_tel['cabin_temp_c'])
        rh_pct = float(latest_tel['rh_pct'])
        transit_hrs = float(latest_tel['transit_hours'])
        sensor_status = str(latest_tel['sensor_health_status'])
        decay_calc = dk.compute_transit_decay(cabin_temp, rh_pct, transit_hrs)
    else:
        decay_calc = dk.compute_transit_decay(12.0, 85.0, 28.0)
        sensor_status = 'HEALTHY'

    # 3. Compute Deterministic LP Procurement Optimization
    latest_spot_price = float(df_mandi_origin.iloc[0]['modal_price']) if not df_mandi_origin.empty else 1800.0
    latest_dest_price = float(df_mandi_dest.iloc[0]['modal_price']) if not df_mandi_dest.empty else 2800.0
    
    farmers_list = []
    if not df_contracts.empty:
        for _, f_row in df_contracts.iterrows():
            farmers_list.append({
                'farmer_id': f_row['farmer_id'],
                'farmer_name': f_row['farmer_name'],
                'floor_price_qtl': float(f_row['contract_floor_price']),
                'capacity_mt': float(f_row['committed_volume_mt']),
                'brix': float(f_row['brix_level']),
                'moisture': float(f_row['moisture_pct']),
                'grade_a_ratio': float(f_row['grade_a_ratio'])
            })
    
    lp_opt = ProcurementOptimizer(commodity)
    lp_plan = lp_opt.optimize_procurement(
        target_volume_mt=100.0,
        spot_mandi_price_inr_qtl=latest_spot_price,
        spot_mandi_avail_mt=500.0,
        spot_brix=4.6,
        spot_moisture=94.0,
        spot_grade_a_ratio=0.82,
        farmers_data=farmers_list[:5]
    )

    # 4. Compute SPC Anomalies & Variance Decomposition
    ad = AnomalyDetector(span=14, sigma_multiplier=3.0)
    mandi_joined = pd.merge(df_mandi_origin, df_mandi_dest, on='date', suffixes=('_orig', '_dest')).sort_values('date')
    mandi_joined['net_realized_margin'] = (mandi_joined['modal_price_dest'] - mandi_joined['modal_price_orig']) * 10.0 - 3200.0 - (mandi_joined['modal_price_dest'] * 10.0 * 0.035)
    mandi_joined['corridor'] = corridor
    df_spc = ad.detect_spc_anomalies(mandi_joined, metric_col='net_realized_margin')
    alerts = ad.extract_prioritized_alerts(df_spc)

    # 5. Variance Decomposition
    vd = VarianceDecomposition()
    base_dest_p = float(mandi_joined['modal_price_dest'].iloc[:30].mean() * 10.0) if len(mandi_joined) >= 30 else latest_dest_price * 10.0
    base_orig_p = float(mandi_joined['modal_price_orig'].iloc[:30].mean() * 10.0) if len(mandi_joined) >= 30 else latest_spot_price * 10.0
    
    current_transit_cost = float(latest_tel['total_transit_cost']) if latest_tel is not None else 3200.0
    current_spoilage = decay_calc['spoilage_loss_pct']
    
    v_decomp = vd.decompose_margin_variance(
        baseline_period={
            'dest_price_mt': base_dest_p,
            'proc_price_mt': base_orig_p,
            'transit_cost_mt': 3200.0,
            'spoilage_pct': 3.0
        },
        current_period={
            'dest_price_mt': latest_dest_price * 10.0,
            'proc_price_mt': lp_plan.get('blended_procurement_cost_mt', latest_spot_price * 10.0),
            'transit_cost_mt': current_transit_cost,
            'spoilage_pct': current_spoilage
        },
        volume_mt=100.0
    )

    # 6. Assess Data Integrity & Freshness
    freshness = float(df_export.iloc[0]['data_freshness_score']) if not df_export.empty else 0.95
    if state.get('raw_data_freshness') is not None:
        freshness = state['raw_data_freshness']
        
    iot_integrity = 0.25 if sensor_status == 'STALE_TRANSMISSION' else 0.96
    if state.get('iot_integrity_score') is not None:
        iot_integrity = state['iot_integrity_score']
        
    r2_score = 0.92
    if state.get('model_r2_score') is not None:
        r2_score = state['model_r2_score']

    # Update state
    state['raw_data_freshness'] = round(freshness, 2)
    state['iot_integrity_score'] = round(iot_integrity, 2)
    state['model_r2_score'] = round(r2_score, 2)
    state['deterministic_kpi_summary'] = {
        'origin_mandi_price_qtl': latest_spot_price,
        'dest_wholesale_price_qtl': latest_dest_price,
        'spatial_spread_qtl': round(latest_dest_price - latest_spot_price - (current_transit_cost / 10.0), 2),
        'blended_procurement_cost_qtl': lp_plan.get('blended_procurement_cost_qtl', latest_spot_price),
        'transit_spoilage_pct': current_spoilage,
        'net_realized_margin_mt': v_decomp['current_nrm_inr_mt'],
        'ebitda_impact_inr': v_decomp['total_enterprise_ebitda_impact_inr']
    }
    state['decay_metrics'] = decay_calc
    state['procurement_opt_plan'] = lp_plan
    state['spc_anomalies'] = alerts[:5]
    state['variance_decomposition'] = v_decomp
    state['contextual_news'] = df_news.to_dict(orient='records')
    
    return state
