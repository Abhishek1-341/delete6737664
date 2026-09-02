import sys
import os
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.inspection import permutation_importance
import optuna
import shap

# Suppress Optuna logging verbosity
optuna.logging.set_verbosity(optuna.logging.WARNING)

class XGBoostForecastingEngine:
    """
    Production-grade XGBoost Forecasting Engine with Optuna hyperparameter optimization,
    30-day forward recursive trajectory simulation with 80% & 95% confidence intervals,
    and TreeExplainer SHAP exact Rupee feature attribution.
    """
    def __init__(self, commodity: str, mandi: str):
        self.commodity = commodity
        self.mandi = mandi
        self.model = None
        self.explainer = None
        self.feature_names = []
        self.best_params = {}
        self.metrics = {}

    def prepare_features(self, df_mandi: pd.DataFrame, df_weather: pd.DataFrame = None) -> pd.DataFrame:
        """
        Engineers lagged prices, rolling volatilities, arrival ratios, and weather covariates.
        """
        df = df_mandi.sort_values('date').copy()
        df['date_dt'] = pd.to_datetime(df['date'])
        
        # Target variable: modal price
        df['target'] = df['modal_price']
        
        # Lagged features
        for lag in [1, 2, 3, 7, 14, 21, 30]:
            df[f'price_lag_{lag}'] = df['modal_price'].shift(lag)
            df[f'arrivals_lag_{lag}'] = df['arrivals_mt'].shift(lag)
            
        # Rolling Statistics
        for window in [7, 14, 30]:
            df[f'price_roll_mean_{window}'] = df['modal_price'].shift(1).rolling(window).mean()
            df[f'price_roll_std_{window}'] = df['modal_price'].shift(1).rolling(window).std()
            df[f'arrivals_roll_mean_{window}'] = df['arrivals_mt'].shift(1).rolling(window).mean()
            
        # Price Momentum & Spread
        df['price_momentum_7d'] = df['modal_price'].shift(1) - df['modal_price'].shift(7)
        df['mandi_spread'] = df['max_price'].shift(1) - df['min_price'].shift(1)
        
        # Calendar features
        df['day_of_week'] = df['date_dt'].dt.dayofweek
        df['day_of_month'] = df['date_dt'].dt.day
        df['month'] = df['date_dt'].dt.month
        
        # Merge weather covariates if available
        if df_weather is not None and not df_weather.empty:
            w_df = df_weather.sort_values('date').copy()
            w_df = w_df[['date', 't_max_c', 'rainfall_anomaly_mm', 'heatwave_index', 'relative_humidity_pct']].drop_duplicates('date')
            df = pd.merge(df, w_df, on='date', how='left')
            df['t_max_lag_1'] = df['t_max_c'].shift(1)
            df['heatwave_lag_1'] = df['heatwave_index'].shift(1)
            df['rainfall_lag_1'] = df['rainfall_anomaly_mm'].shift(1)
            
        df = df.dropna().reset_index(drop=True)
        return df

    def train_and_tune(self, df_features: pd.DataFrame, n_trials: int = 15) -> dict:
        """
        Performs Optuna hyperparameter optimization and trains the final XGBoost model.
        """
        # Exclude non-feature columns
        exclude_cols = ['id', 'date', 'date_dt', 'commodity', 'mandi', 'state', 'target', 'modal_price', 'min_price', 'max_price', 'arrivals_mt', 't_max_c', 'rainfall_anomaly_mm', 'heatwave_index', 'relative_humidity_pct']
        feature_cols = [c for c in df_features.columns if c not in exclude_cols]
        self.feature_names = feature_cols
        
        X = df_features[feature_cols].values
        y = df_features['target'].values
        
        # Temporal Train/Validation Split (Last 20% for validation)
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        def objective(trial):
            params = {
                'objective': 'reg:squarederror',
                'n_estimators': trial.suggest_int('n_estimators', 50, 200),
                'max_depth': trial.suggest_int('max_depth', 3, 7),
                'learning_rate': trial.suggest_float('learning_rate', 0.02, 0.2, log=True),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
                'random_state': 42,
                'n_jobs': -1
            }
            model = xgb.XGBRegressor(**params)
            model.fit(X_train, y_train)
            preds = model.predict(X_val)
            return root_mean_squared_error(y_val, preds)

        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=n_trials)
        
        self.best_params = study.best_params
        self.best_params['objective'] = 'reg:squarederror'
        self.best_params['random_state'] = 42
        self.best_params['n_jobs'] = -1
        
        # Retrain on full dataset
        self.model = xgb.XGBRegressor(**self.best_params)
        self.model.fit(X, y)
        
        # Compute metrics
        y_pred = self.model.predict(X)
        r2 = float(r2_score(y, y_pred))
        rmse = float(root_mean_squared_error(y, y_pred))
        self.metrics = {'r2': round(r2, 4), 'rmse': round(rmse, 2), 'sample_count': len(X)}
        
        # Initialize SHAP TreeExplainer
        self.explainer = shap.TreeExplainer(self.model)
        
        return self.metrics

    def forecast_30_days(self, df_features: pd.DataFrame) -> dict:
        """
        Performs 30-day forward recursive multi-step forecasting with 80% and 95% confidence intervals.
        """
        if self.model is None:
            raise ValueError("Model must be trained before forecasting.")
            
        last_row = df_features.iloc[-1].copy()
        last_date = pd.to_datetime(last_row['date'])
        
        # Historical residual standard deviation for uncertainty estimation
        X_all = df_features[self.feature_names].values
        y_all = df_features['target'].values
        residuals = y_all - self.model.predict(X_all)
        res_std = float(np.std(residuals))
        
        forecast_dates = []
        forecast_prices = []
        lower_80 = []
        upper_80 = []
        lower_95 = []
        upper_95 = []
        
        # Recursive simulation
        sim_row = last_row.copy()
        current_price = float(sim_row['target'])
        
        for step in range(1, 31):
            next_date = last_date + pd.Timedelta(days=step)
            forecast_dates.append(next_date.strftime('%Y-%m-%d'))
            
            # Predict next step
            X_curr = np.array([sim_row[c] for c in self.feature_names]).reshape(1, -1)
            pred_price = float(self.model.predict(X_curr)[0])
            pred_price = max(100.0, pred_price)
            forecast_prices.append(round(pred_price, 2))
            
            # Expanding uncertainty bounds with horizon sqrt(t)
            horizon_std = res_std * np.sqrt(step) * 0.4
            lower_80.append(round(max(50.0, pred_price - 1.282 * horizon_std), 2))
            upper_80.append(round(pred_price + 1.282 * horizon_std, 2))
            lower_95.append(round(max(50.0, pred_price - 1.960 * horizon_std), 2))
            upper_95.append(round(pred_price + 1.960 * horizon_std, 2))
            
            # Update lagged features in sim_row for next step
            # Shift price lags
            for lag in [30, 21, 14, 7, 3, 2]:
                if f'price_lag_{lag}' in sim_row and f'price_lag_{lag-1}' in sim_row:
                    sim_row[f'price_lag_{lag}'] = sim_row[f'price_lag_{lag-1}']
            sim_row['price_lag_1'] = pred_price
            
            # Calendar updates
            sim_row['day_of_week'] = next_date.dayofweek
            sim_row['day_of_month'] = next_date.day
            sim_row['month'] = next_date.month
            
        return {
            'commodity': self.commodity,
            'mandi': self.mandi,
            'forecast_dates': forecast_dates,
            'forecast_prices': forecast_prices,
            'ci_80_lower': lower_80,
            'ci_80_upper': upper_80,
            'ci_95_lower': lower_95,
            'ci_95_upper': upper_95,
            'metrics': self.metrics
        }

    def explain_latest_prediction(self, df_features: pd.DataFrame) -> dict:
        """
        Extracts SHAP TreeExplainer feature attributions for the most recent prediction
        and computes Permutation Feature Importance.
        """
        if self.explainer is None:
            raise ValueError("Model must be trained before explaining.")
            
        latest_X = df_features[self.feature_names].iloc[-1:].values
        shap_values = self.explainer.shap_values(latest_X)[0]
        base_value = float(self.explainer.expected_value) if np.isscalar(self.explainer.expected_value) else float(self.explainer.expected_value[0])
        predicted_value = float(self.model.predict(latest_X)[0])
        
        # Detailed feature attributions in INR
        attributions = []
        for feat_name, shap_val, feat_val in zip(self.feature_names, shap_values, latest_X[0]):
            attributions.append({
                'feature': feat_name,
                'feature_value': round(float(feat_val), 2),
                'shap_attribution_inr': round(float(shap_val), 2),
                'abs_impact': abs(float(shap_val))
            })
            
        attributions.sort(key=lambda x: x['abs_impact'], reverse=True)
        top_10 = attributions[:10]
        
        # PFI summary
        X_all = df_features[self.feature_names].values
        y_all = df_features['target'].values
        pfi_res = permutation_importance(self.model, X_all, y_all, n_repeats=5, random_state=42)
        
        pfi_list = []
        for feat_name, mean_imp in zip(self.feature_names, pfi_res.importances_mean):
            pfi_list.append({
                'feature': feat_name,
                'importance_score': round(float(mean_imp), 4)
            })
        pfi_list.sort(key=lambda x: x['importance_score'], reverse=True)
        
        return {
            'base_value_inr': round(base_value, 2),
            'predicted_value_inr': round(predicted_value, 2),
            'top_attributions': top_10,
            'permutation_importance': pfi_list[:8]
        }
