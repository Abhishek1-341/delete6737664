import numpy as np
import pandas as pd

class AnomalyDetector:
    """
    Statistical Process Control (SPC) Anomaly Detector applying EWMA and 3-Sigma
    control bands to separate random commodity price noise from actionable supply chain disruptions.
    """
    def __init__(self, span: int = 14, sigma_multiplier: float = 3.0, materiality_pct_threshold: float = 10.0):
        self.span = span
        self.sigma_multiplier = sigma_multiplier
        self.materiality_pct_threshold = materiality_pct_threshold

    def detect_spc_anomalies(
        self,
        df: pd.DataFrame,
        metric_col: str = 'net_realized_margin',
        date_col: str = 'date',
        group_col: str = 'corridor'
    ) -> pd.DataFrame:
        """
        Applies EWMA smoothing and 3-Sigma control limits on a time series DataFrame.
        """
        df_sorted = df.sort_values(date_col).copy()
        results = []
        
        groups = df_sorted.groupby(group_col) if group_col in df_sorted.columns else [('all', df_sorted)]
        
        for g_name, g_df in groups:
            g_df = g_df.copy()
            # Calculate EWMA
            g_df['ewma_mean'] = g_df[metric_col].ewm(span=self.span, adjust=False).mean()
            g_df['ewma_std'] = g_df[metric_col].ewm(span=self.span, adjust=False).std().fillna(g_df[metric_col].std())
            # Replace zero std with minimum epsilon
            g_df['ewma_std'] = g_df['ewma_std'].replace(0, 1.0)
            
            # Control Limits
            g_df['ucl'] = g_df['ewma_mean'] + self.sigma_multiplier * g_df['ewma_std']
            g_df['lcl'] = g_df['ewma_mean'] - self.sigma_multiplier * g_df['ewma_std']
            
            # Z-Score
            g_df['z_score'] = (g_df[metric_col] - g_df['ewma_mean']) / g_df['ewma_std']
            
            # Week-over-Week (7 day lag) percentage change
            g_df['wow_change_pct'] = g_df[metric_col].pct_change(periods=7) * 100.0
            
            # Anomaly Classification
            conditions = [
                (g_df['z_score'] <= -self.sigma_multiplier) | (g_df['wow_change_pct'] <= -20.0),
                (g_df['z_score'] <= -2.0) | (g_df['wow_change_pct'] <= -self.materiality_pct_threshold),
                (g_df['z_score'] >= self.sigma_multiplier) | (g_df['wow_change_pct'] >= 25.0)
            ]
            choices = ['CRITICAL_ANOMALY', 'WARNING_ANOMALY', 'POSITIVE_ARBITRAGE_SURGE']
            g_df['anomaly_status'] = np.select(conditions, choices, default='NORMAL')
            
            # Materiality Score (0 to 100)
            abs_z = g_df['z_score'].abs()
            abs_wow = g_df['wow_change_pct'].abs().fillna(0)
            g_df['materiality_score'] = np.clip((abs_z / 3.0) * 50.0 + (abs_wow / 30.0) * 50.0, 0.0, 100.0).round(1)
            
            results.append(g_df)
            
        return pd.concat(results, ignore_index=True)

    def extract_prioritized_alerts(self, df_with_spc: pd.DataFrame, min_materiality: float = 40.0) -> list:
        """
        Extracts and prioritizes active anomaly alerts sorted by materiality score.
        """
        anomalous = df_with_spc[
            (df_with_spc['anomaly_status'] != 'NORMAL') & 
            (df_with_spc['materiality_score'] >= min_materiality)
        ].copy()
        
        if anomalous.empty:
            return []
            
        alerts = []
        for _, row in anomalous.sort_values(by='materiality_score', ascending=False).iterrows():
            alerts.append({
                'date': row.get('date', 'N/A'),
                'commodity': row.get('commodity', 'All'),
                'corridor': row.get('corridor', row.get('origin_mandi', 'System')),
                'anomaly_status': row['anomaly_status'],
                'materiality_score': float(row['materiality_score']),
                'z_score': round(float(row['z_score']), 2),
                'wow_change_pct': round(float(row.get('wow_change_pct', 0.0)), 1),
                'actual_value': round(float(row.get('net_realized_margin', 0.0)), 2),
                'expected_ewma': round(float(row.get('ewma_mean', 0.0)), 2),
                'lcl': round(float(row.get('lcl', 0.0)), 2),
                'ucl': round(float(row.get('ucl', 0.0)), 2)
            })
        return alerts
