"""PyTorch Dataset for stock time series with sliding windows.

Memory-efficient: stores per-stock arrays in memory but supports
stock subsampling to limit total memory usage.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import random
from config import *


class StockDataset(Dataset):
    """Sliding window dataset with optional stock subsampling."""

    def __init__(self, df, feature_cols, date_start, date_end,
                 seq_len=SEQ_LEN, pred_days=PRED_DAYS, stock_sample=1000):
        """
        Args:
            df: DataFrame with features
            feature_cols: feature column names
            date_start, date_end: date range (int YYYYMMDD)
            seq_len: input sequence length
            pred_days: prediction horizon
            stock_sample: number of stocks to sample (None = all)
        """
        self.feature_cols = feature_cols
        self.seq_len = seq_len
        self.pred_days = pred_days
        self.n_features = len(feature_cols)

        # Filter by date range
        mask = (df["trade_date"] >= date_start) & (df["trade_date"] <= date_end)
        df_filtered = df[mask]

        # Get all stocks in this period
        all_stocks = sorted(df_filtered["ts_code"].unique())
        n_stocks = len(all_stocks)

        # Subsample if requested
        if stock_sample and stock_sample < n_stocks:
            rng = np.random.RandomState(42)
            all_stocks = rng.choice(all_stocks, stock_sample, replace=False).tolist()

        print(f"Building dataset: {len(all_stocks)} stocks...")

        # Build per-stock arrays
        self.samples = []
        self.stock_data = {}
        n_samples = 0

        for ts_code in all_stocks:
            stock_df = df_filtered[df_filtered["ts_code"] == ts_code].sort_values("trade_date")
            stock_df = stock_df.reset_index(drop=True)

            if len(stock_df) < seq_len + pred_days:
                continue

            features = stock_df[self.feature_cols].values.astype(np.float32)
            targets = stock_df["target_ret_1d"].values.astype(np.float32)
            dates = stock_df["trade_date"].values

            # NaN-safe
            features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
            targets = np.nan_to_num(targets, nan=0.0, posinf=0.0, neginf=0.0)

            self.stock_data[ts_code] = {
                "features": features,
                "targets": targets,
                "dates": dates,
            }

            # Valid sample positions
            for i in range(seq_len - 1, len(stock_df) - pred_days):
                self.samples.append((ts_code, i))
                n_samples += 1

        self.date_start = date_start
        self.date_end = date_end
        print(f"  {n_samples} samples from {len(self.stock_data)} stocks "
              f"[{date_start}, {date_end}]")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ts_code, end_idx = self.samples[idx]
        data = self.stock_data[ts_code]

        start_idx = end_idx - self.seq_len + 1
        features = data["features"][start_idx:end_idx + 1].copy()
        target = data["targets"][end_idx]

        # Per-window z-score normalization
        mean = features.mean(axis=0, keepdims=True)
        std = features.std(axis=0, keepdims=True) + 1e-8
        features = (features - mean) / std

        return torch.from_numpy(features), torch.tensor(target)


def get_dataloaders(df, feature_cols, batch_size=BATCH_SIZE,
                    train_stocks=1000, val_stocks=2000):
    """Create train and validation dataloaders with subsampling."""
    train_dataset = StockDataset(df, feature_cols, TRAIN_START, TRAIN_END,
                                  stock_sample=train_stocks)
    val_dataset = StockDataset(df, feature_cols, VAL_START, VAL_END,
                                stock_sample=val_stocks)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True if DEVICE.type == "cuda" else False,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True if DEVICE.type == "cuda" else False,
    )

    return train_loader, val_loader


if __name__ == "__main__":
    from features import build_features, get_feature_columns
    df = build_features()
    fc = get_feature_columns(df)
    ds = StockDataset(df, fc, 20240101, 20240131, stock_sample=100)
    x, y = ds[0]
    print(f"Sample: x={x.shape}, y={y.item():.6f}")
