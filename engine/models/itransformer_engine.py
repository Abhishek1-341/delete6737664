import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd

class VariateEmbedding(nn.Module):
    """
    Embeds the entire lookback sequence of each variate into a d_model representation.
    """
    def __init__(self, lookback_len: int, d_model: int):
        super().__init__()
        self.linear = nn.Linear(lookback_len, d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        # x shape: (batch_size, n_variates, lookback_len)
        emb = self.linear(x)  # (batch_size, n_variates, d_model)
        return self.dropout(emb)

class iTransformerModel(nn.Module):
    """
    Inverted Transformer Architecture:
    Variates are inverted as tokens; self-attention is computed across variates (channels)
    to capture multivariate physical dependencies.
    """
    def __init__(self, n_variates: int, lookback_len: int, forecast_len: int, d_model: int = 64, n_heads: int = 4, d_ff: int = 128):
        super().__init__()
        self.n_variates = n_variates
        self.lookback_len = lookback_len
        self.forecast_len = forecast_len
        
        self.embedding = VariateEmbedding(lookback_len, d_model)
        self.attn_norm = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, batch_first=True)
        
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_ff, d_model)
        )
        self.ffn_norm = nn.LayerNorm(d_model)
        
        # Projection head mapping d_model to forecast_len
        self.projector = nn.Linear(d_model, forecast_len)

    def forward(self, x):
        # x: (batch_size, n_variates, lookback_len)
        emb = self.embedding(x)  # (B, V, d_model)
        
        # Multihead self-attention across variates
        norm_emb = self.attn_norm(emb)
        attn_out, attn_weights = self.self_attn(norm_emb, norm_emb, norm_emb, need_weights=True)
        emb = emb + attn_out
        
        # FFN
        norm_ffn = self.ffn_norm(emb)
        emb = emb + self.ffn(norm_ffn)
        
        # Project each variate to future forecast_len
        out = self.projector(emb)  # (B, V, forecast_len)
        return out, attn_weights

class iTransformerDeepLearningEngine:
    """
    End-to-end wrapper for training, forecasting, extracting variate attention maps,
    and evaluating channel permutation importance with PyTorch.
    """
    def __init__(self, commodity: str, mandi: str, lookback_len: int = 30, forecast_len: int = 30):
        self.commodity = commodity
        self.mandi = mandi
        self.lookback_len = lookback_len
        self.forecast_len = forecast_len
        self.variate_names = ['modal_price', 'arrivals_mt', 't_max_c', 'rainfall_anomaly_mm', 'heatwave_index']
        self.n_variates = len(self.variate_names)
        self.model = None
        self.means = np.zeros(self.n_variates)
        self.stds = np.ones(self.n_variates)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def prepare_multivariate_dataset(self, df_mandi: pd.DataFrame, df_weather: pd.DataFrame) -> np.ndarray:
        """
        Extracts synchronized multivariate time-series array (T, V).
        """
        m_df = df_mandi.sort_values('date').copy()
        w_df = df_weather.sort_values('date').drop_duplicates('date').copy()
        
        merged = pd.merge(m_df, w_df, on='date', how='inner')
        # Ensure all columns exist
        for col in self.variate_names:
            if col not in merged.columns:
                merged[col] = 0.0
                
        data_matrix = merged[self.variate_names].values.astype(np.float32)
        return data_matrix

    def train(self, data_matrix: np.ndarray, epochs: int = 35) -> dict:
        """
        Normalizes series, forms sliding window datasets, and trains iTransformer.
        """
        # Fit normalization parameters
        self.means = np.mean(data_matrix, axis=0)
        self.stds = np.std(data_matrix, axis=0)
        self.stds[self.stds == 0] = 1.0
        
        norm_data = (data_matrix - self.means) / self.stds
        
        # Create sliding windows
        X_list, y_list = [], []
        total_len = len(norm_data)
        window_size = self.lookback_len + self.forecast_len
        
        for i in range(total_len - window_size + 1):
            window = norm_data[i : i + window_size]
            X_window = window[: self.lookback_len].T  # (V, L)
            y_window = window[self.lookback_len :].T  # (V, H)
            X_list.append(X_window)
            y_list.append(y_window)
            
        if len(X_list) == 0:
            raise ValueError(f"Insufficient historical data ({total_len} rows) for lookback {self.lookback_len} + forecast {self.forecast_len}")
            
        X_tensor = torch.tensor(np.array(X_list), dtype=torch.float32).to(self.device)
        y_tensor = torch.tensor(np.array(y_list), dtype=torch.float32).to(self.device)
        
        self.model = iTransformerModel(
            n_variates=self.n_variates,
            lookback_len=self.lookback_len,
            forecast_len=self.forecast_len,
            d_model=64,
            n_heads=4,
            d_ff=128
        ).to(self.device)
        
        criterion = nn.MSELoss()
        optimizer = optim.AdamW(self.model.parameters(), lr=0.003, weight_decay=1e-4)
        
        self.model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            out, _ = self.model(X_tensor)
            loss = criterion(out, y_tensor)
            loss.backward()
            optimizer.step()
            
        return {'final_loss': round(float(loss.item()), 5), 'epochs': epochs, 'device': str(self.device)}

    def forecast_and_explain(self, data_matrix: np.ndarray) -> dict:
        """
        Generates 30-day multivariate forecasts and extracts the cross-variate attention matrix.
        """
        if self.model is None:
            raise ValueError("iTransformer must be trained before forecasting.")
            
        self.model.eval()
        recent_window = data_matrix[-self.lookback_len:]
        norm_recent = (recent_window - self.means) / self.stds
        X_in = torch.tensor(norm_recent.T, dtype=torch.float32).unsqueeze(0).to(self.device)  # (1, V, L)
        
        with torch.no_grad():
            out, attn_weights = self.model(X_in)
            
        out_np = out.squeeze(0).cpu().numpy()  # (V, H)
        attn_np = attn_weights.squeeze(0).cpu().numpy()  # (V, V)
        
        # Denormalize
        denorm_forecast = (out_np.T * self.stds) + self.means  # (H, V)
        price_forecast = denorm_forecast[:, 0]
        
        # Price channel attention distribution across exogenous variates
        price_attn = attn_np[0]  # Attention paid by Price to [Price, Arrivals, T_max, Rainfall, Heatwave]
        attn_dict = {
            self.variate_names[i]: round(float(price_attn[i]), 4) for i in range(self.n_variates)
        }
        
        # Channel Permutation Importance (Shuffling lookback variates)
        base_pred_price = price_forecast.copy()
        channel_sensitivity = {}
        
        for v_idx, v_name in enumerate(self.variate_names):
            if v_name == 'modal_price':
                continue
            X_perm = X_in.clone()
            # Shuffle the lookback along temporal dimension
            perm_indices = torch.randperm(self.lookback_len)
            X_perm[0, v_idx, :] = X_perm[0, v_idx, perm_indices]
            
            with torch.no_grad():
                out_perm, _ = self.model(X_perm)
            perm_price = (out_perm.squeeze(0).cpu().numpy().T * self.stds + self.means)[:, 0]
            mae_delta = float(np.mean(np.abs(perm_price - base_pred_price)))
            channel_sensitivity[v_name] = round(mae_delta, 2)
            
        return {
            'commodity': self.commodity,
            'mandi': self.mandi,
            'forecast_horizon_days': self.forecast_len,
            'price_forecast': [round(float(p), 2) for p in price_forecast],
            'variate_names': self.variate_names,
            'full_attention_matrix': [[round(float(val), 4) for val in row] for row in attn_np],
            'price_variate_attention': attn_dict,
            'channel_sensitivity_inr': channel_sensitivity
        }
