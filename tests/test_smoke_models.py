import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from data.database import query_df
from engine.models import XGBoostForecastingEngine, iTransformerDeepLearningEngine

print("Testing XGBoost and iTransformer engines on Nashik Tomato data...")
df_mandi = query_df("SELECT * FROM mandi_spot_ledger WHERE commodity='Tomato' AND mandi='Nashik'")
df_weather = query_df("SELECT * FROM macro_weather_ledger WHERE region='Maharashtra'")

print(f"Retrieved {len(df_mandi)} mandi records and {len(df_weather)} weather records.")

# Test XGBoost Engine
xgb_eng = XGBoostForecastingEngine('Tomato', 'Nashik')
df_feat = xgb_eng.prepare_features(df_mandi, df_weather)
metrics = xgb_eng.train_and_tune(df_feat, n_trials=5)
print("XGBoost Metrics:", metrics)

fc = xgb_eng.forecast_30_days(df_feat)
print("XGBoost 30-day forecast sample (first 5 days):", fc['forecast_prices'][:5])

exp = xgb_eng.explain_latest_prediction(df_feat)
print("SHAP Top 3 Attributions:", exp['top_attributions'][:3])

# Test iTransformer Engine
itr_eng = iTransformerDeepLearningEngine('Tomato', 'Nashik', lookback_len=30, forecast_len=30)
data_mat = itr_eng.prepare_multivariate_dataset(df_mandi, df_weather)
res_train = itr_eng.train(data_mat, epochs=15)
print("iTransformer Train:", res_train)

itr_fc = itr_eng.forecast_and_explain(data_mat)
print("iTransformer Forecast sample (first 5 days):", itr_fc['price_forecast'][:5])
print("iTransformer Price Variate Attention:", itr_fc['price_variate_attention'])
print("iTransformer Channel Sensitivity:", itr_fc['channel_sensitivity_inr'])
print("ALL ML/DL MODELS TESTED SUCCESSFULLY!")
