import sys
import os
import pytest
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine import ProcurementOptimizer, BiophysicalDecayKinetics, AnomalyDetector, VarianceDecomposition
from engine.models import XGBoostForecastingEngine, iTransformerDeepLearningEngine
from agent import run_hyperopt_pipeline

def test_procurement_optimizer_optimal():
    opt = ProcurementOptimizer('Tomato')
    farmers = [
        {'farmer_id': 'FAR-1', 'farmer_name': 'Kailash', 'floor_price_qtl': 1650, 'capacity_mt': 80, 'brix': 5.2, 'moisture': 93.0, 'grade_a_ratio': 0.88},
        {'farmer_id': 'FAR-2', 'farmer_name': 'Sanjay', 'floor_price_qtl': 1620, 'capacity_mt': 70, 'brix': 4.9, 'moisture': 94.0, 'grade_a_ratio': 0.85}
    ]
    res = opt.optimize_procurement(
        target_volume_mt=100.0,
        spot_mandi_price_inr_qtl=2100.0,
        spot_mandi_avail_mt=300.0,
        spot_brix=4.6,
        spot_moisture=94.5,
        spot_grade_a_ratio=0.80,
        farmers_data=farmers,
        min_grade_a_pct=0.82,
        min_brix=4.7
    )
    assert res['status'] == 'OPTIMAL'
    assert res['total_allocated_mt'] >= 99.9
    assert res['blended_procurement_cost_mt'] > 0

def test_biophysical_decay_kinetics():
    dk = BiophysicalDecayKinetics('Tomato')
    normal = dk.compute_transit_decay(cabin_temp_c=12.0, rh_pct=85.0, transit_hours=28.0)
    heatwave = dk.compute_transit_decay(cabin_temp_c=24.0, rh_pct=92.0, transit_hours=52.0)
    
    assert normal['spoilage_loss_pct'] < heatwave['spoilage_loss_pct']
    assert normal['decay_severity'] == 'NORMAL'
    assert heatwave['decay_severity'] == 'CRITICAL_SPOILAGE'

def test_variance_decomposition_math_identity():
    vd = VarianceDecomposition()
    baseline = {'dest_price_mt': 25000, 'proc_price_mt': 16000, 'transit_cost_mt': 3200, 'spoilage_pct': 3.0}
    current = {'dest_price_mt': 27000, 'proc_price_mt': 17500, 'transit_cost_mt': 4600, 'spoilage_pct': 11.0}
    res = vd.decompose_margin_variance(baseline, current, volume_mt=100.0)
    
    sum_deltas = sum(res['delta_components'].values())
    assert abs(res['delta_nrm_inr_mt'] - sum_deltas) < 1e-4

def test_spc_anomaly_detector():
    ad = AnomalyDetector(span=14, sigma_multiplier=3.0)
    dates = pd.date_range('2026-01-01', periods=50).strftime('%Y-%m-%d')
    margins = [5000.0 + np.random.normal(0, 100) for _ in range(45)] + [-2000.0, -2500.0, -3000.0, -3200.0, -3500.0]
    df = pd.DataFrame({'date': dates, 'net_realized_margin': margins, 'corridor': ['Nashik-Delhi'] * 50})
    
    spc_df = ad.detect_spc_anomalies(df)
    alerts = ad.extract_prioritized_alerts(spc_df)
    assert len(alerts) > 0
    assert alerts[0]['anomaly_status'] == 'CRITICAL_ANOMALY'

def test_itransformer_multivariate():
    itr = iTransformerDeepLearningEngine('Tomato', 'Nashik', lookback_len=20, forecast_len=10)
    synthetic_data = np.random.randn(80, 5).astype(np.float32)
    train_metrics = itr.train(synthetic_data, epochs=5)
    assert train_metrics['final_loss'] > 0
    fc = itr.forecast_and_explain(synthetic_data)
    assert len(fc['price_forecast']) == 10
    assert len(fc['full_attention_matrix']) == 5
