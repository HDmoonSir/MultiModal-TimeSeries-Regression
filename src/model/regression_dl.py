import torch
from torch import nn
import math
import typing as tp
from src.config.config import ModelConfig


class PositionalEncoding(nn.Module):
    """Helper class for adding positional encoding to Transformer."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000) -> None:
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[: x.size(0), :]
        return self.dropout(x)


class MultiModalRegressionModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super(MultiModalRegressionModel, self).__init__()
        self.cfg = cfg
        self.model_type = cfg.model_type

        # --- Tabular Branch ---
        self.tabular_mlp = nn.Sequential(
            nn.Linear(cfg.tabular_input_dim, cfg.model_dim * 2),
            nn.ReLU(),
            nn.Dropout(cfg.dropout_rate),
            nn.Linear(cfg.model_dim * 2, cfg.model_dim),
        )

        # --- Time Series Branch ---
        if self.model_type == "lstm":
            self.ts_encoder = nn.LSTM(
                input_size=cfg.timeseries_input_dim,
                hidden_size=cfg.lstm_hidden_dim,
                num_layers=cfg.lstm_n_layers,
                batch_first=True,
                dropout=cfg.dropout_rate if cfg.lstm_n_layers > 1 else 0,
            )
            # Project LSTM output to common model dimension
            self.ts_projector = nn.Linear(cfg.lstm_hidden_dim, cfg.model_dim)

        elif self.model_type == "cnn":
            self.ts_encoder = nn.Sequential(
                nn.Conv1d(
                    in_channels=cfg.timeseries_input_dim,
                    out_channels=cfg.cnn_out_channels,
                    kernel_size=cfg.cnn_kernel_size,
                    padding="same",
                ),
                nn.ReLU(),
                nn.Conv1d(
                    in_channels=cfg.cnn_out_channels,
                    out_channels=cfg.model_dim,
                    kernel_size=cfg.cnn_kernel_size,
                    padding="same",
                ),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),  # Global Average Pooling
            )

        elif self.model_type == "transformer":
            self.ts_input_proj = nn.Linear(cfg.timeseries_input_dim, cfg.model_dim)
            self.pos_encoder = PositionalEncoding(cfg.model_dim, cfg.dropout_rate)
            encoder_layers = nn.TransformerEncoderLayer(
                d_model=cfg.model_dim,
                nhead=cfg.transformer_nhead,
                dim_feedforward=cfg.model_dim * 4,
                dropout=cfg.dropout_rate,
                batch_first=True,
            )
            self.ts_encoder = nn.TransformerEncoder(
                encoder_layers, num_layers=cfg.transformer_n_layers
            )

        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

        # --- Fusion MLP ---
        # Concatenated feature dimension: model_dim from tabular + model_dim from time series
        fusion_input_dim = cfg.model_dim * 2
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_input_dim, fusion_input_dim // 2),
            nn.ReLU(),
            nn.Dropout(cfg.dropout_rate),
            nn.Linear(fusion_input_dim // 2, cfg.output_dim),
        )

    def forward(self, ts_data: torch.Tensor, tab_data: torch.Tensor) -> torch.Tensor:
        # --- Process Tabular Data ---
        tab_features = self.tabular_mlp(tab_data)

        # --- Process Time Series Data ---
        if self.model_type == "lstm":
            # LSTM output: (batch, seq_len, hidden_dim), hidden: (num_layers, batch, hidden_dim)
            _, (hidden, _) = self.ts_encoder(ts_data)
            # Get the last layer's hidden state
            ts_features = hidden[-1, :, :]
            ts_features = self.ts_projector(ts_features)

        elif self.model_type == "cnn":
            # Input shape for Conv1d: (batch, channels, seq_len)
            ts_data_permuted = ts_data.permute(0, 2, 1)
            ts_features = self.ts_encoder(ts_data_permuted)
            ts_features = ts_features.squeeze(-1)  # Remove the last dimension

        elif self.model_type == "transformer":
            ts_proj = self.ts_input_proj(ts_data)
            # Transformer expects (seq_len, batch, features) if batch_first=False
            # but we use batch_first=True, so (batch, seq_len, features)
            ts_encoded = self.pos_encoder(ts_proj)
            transformer_out = self.ts_encoder(ts_encoded)
            # Use the output of the [CLS] token or average pooling. Here we average.
            ts_features = transformer_out.mean(dim=1)

        # --- Concatenate & Fuse ---
        combined_features = torch.cat((tab_features, ts_features), dim=1)

        # --- Final Prediction ---
        output = self.fusion_mlp(combined_features)

        return output.squeeze(-1)  # Squeeze for loss calculation if output_dim is 1
