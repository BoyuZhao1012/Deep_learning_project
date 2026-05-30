"""Deep learning models for stock return prediction.

Two architectures:
1. GRUAttention: Bi-GRU + Multi-Head Attention pooling → MLP head
2. TransformerStock: Transformer Encoder → mean pooling → MLP head
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import *


class PearsonCorrLoss(nn.Module):
    """Pearson correlation loss: maximize correlation between pred and target.

    Loss = -corr(pred, target), ranges from -2 to 0.
    Lower is better (more negative = higher correlation).
    """

    def forward(self, pred, target):
        pred = pred.squeeze()
        target = target.float()

        pred = pred - pred.mean()
        target = target - target.mean()

        pred_std = pred.std() + 1e-8
        target_std = target.std() + 1e-8

        corr = (pred * target).mean() / (pred_std * target_std)
        return -corr


class CombinedLoss(nn.Module):
    """Pearson + MSE combined loss for stable training."""

    def __init__(self, alpha=0.5):
        super().__init__()
        self.alpha = alpha
        self.pearson = PearsonCorrLoss()
        self.mse = nn.MSELoss()

    def forward(self, pred, target):
        pred = pred.squeeze()
        target = target.float()
        p_loss = self.pearson(pred, target)
        m_loss = self.mse(pred, target)
        return self.alpha * p_loss + (1 - self.alpha) * m_loss


class MultiHeadAttentionPooling(nn.Module):
    """Multi-head attention to pool a sequence into a single vector."""

    def __init__(self, d_model, nhead=4, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead

        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [batch, seq_len, d_model]
        B, T, D = x.shape

        q = self.q(x)  # [B, T, D]
        k = self.k(x)  # [B, T, D]
        v = self.v(x)  # [B, T, D]

        # Split heads
        q = q.view(B, T, self.nhead, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.nhead, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.nhead, self.head_dim).transpose(1, 2)

        # Attention
        scale = math.sqrt(self.head_dim)
        attn = (q @ k.transpose(-2, -1)) / scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = attn @ v  # [B, nhead, T, head_dim]
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        out = self.out(out)

        # Mean pool over sequence (learnable query could be added)
        return out.mean(dim=1)  # [B, D]


class GRUAttention(nn.Module):
    """Bi-directional GRU with Multi-Head Attention pooling.

    Architecture:
        Input [B, seq_len, n_features]
        → Linear projection to d_model
        → 2-layer Bi-GRU
        → Multi-Head Attention pooling
        → Residual + LayerNorm
        → MLP head: d_model → d_model/2 → 1
    """

    def __init__(self, n_features, d_model=D_MODEL, num_layers=NUM_LAYERS,
                 nhead=NHEAD, dropout=DROPOUT):
        super().__init__()
        self.n_features = n_features
        self.d_model = d_model

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(n_features, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Bi-GRU
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        # Attention pooling
        self.attention_pool = MultiHeadAttentionPooling(d_model, nhead, dropout)
        self.layer_norm = nn.LayerNorm(d_model)

        # MLP head
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, d_model // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 4, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for name, p in self.named_parameters():
            if "weight" in name and p.dim() >= 2:
                nn.init.xavier_uniform_(p)
            elif "bias" in name:
                nn.init.zeros_(p)

    def forward(self, x):
        # x: [B, seq_len, n_features]
        x = self.input_proj(x)  # [B, seq_len, d_model]
        gru_out, _ = self.gru(x)  # [B, seq_len, d_model]
        pooled = self.attention_pool(gru_out)  # [B, d_model]
        pooled = self.layer_norm(pooled + gru_out.mean(dim=1))  # residual
        return self.head(pooled).squeeze(-1)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for Transformer."""

    def __init__(self, d_model, max_len=100, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x: [B, seq_len, d_model]
        x = x + self.pe[:x.size(1), :]
        return self.dropout(x)


class TransformerStock(nn.Module):
    """Transformer Encoder for stock time series.

    Architecture:
        Input [B, seq_len, n_features]
        → Linear projection to d_model + PositionalEncoding
        → TransformerEncoder (num_layers)
        → Mean pooling
        → MLP head: d_model → d_model/2 → 1
    """

    def __init__(self, n_features, d_model=D_MODEL, num_layers=NUM_LAYERS,
                 nhead=NHEAD, dropout=DROPOUT):
        super().__init__()
        self.n_features = n_features
        self.d_model = d_model

        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len=100, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for name, p in self.named_parameters():
            if "weight" in name and p.dim() >= 2:
                nn.init.xavier_uniform_(p)
            elif "bias" in name:
                nn.init.zeros_(p)

    def forward(self, x):
        # x: [B, seq_len, n_features]
        x = self.input_proj(x)  # [B, seq_len, d_model]
        x = self.pos_encoding(x)
        x = self.transformer(x)  # [B, seq_len, d_model]
        x = x.mean(dim=1)  # [B, d_model]
        return self.head(x).squeeze(-1)


def get_model(n_features, model_type=MODEL_TYPE):
    """Factory function to create the model."""
    if model_type == "gru_attention":
        model = GRUAttention(n_features)
    elif model_type == "transformer":
        model = TransformerStock(n_features)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    print(f"Created {model_type} model with {n_features} features")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,}")
    return model


def get_loss_fn(loss_type="combined"):
    """Factory function for loss."""
    if loss_type == "pearson":
        return PearsonCorrLoss()
    elif loss_type == "combined":
        return CombinedLoss(alpha=0.5)
    elif loss_type == "mse":
        return nn.MSELoss()
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


if __name__ == "__main__":
    from features import build_features, get_feature_columns
    df = build_features()
    fc = get_feature_columns(df)

    for mtype in ["gru_attention", "transformer"]:
        print(f"\n{'='*50}")
        print(f"Testing {mtype}")
        model = get_model(len(fc), mtype).to(DEVICE)
        x = torch.randn(4, SEQ_LEN, len(fc)).to(DEVICE)
        y = model(x)
        print(f"Input: {x.shape} → Output: {y.shape}")

        loss_fn = PearsonCorrLoss()
        target = torch.randn(4)
        loss = loss_fn(y, target)
        print(f"Loss: {loss.item():.4f}")
