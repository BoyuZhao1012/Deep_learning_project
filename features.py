"""Feature engineering for stock prediction - optimized version.

Strategy:
1. Read processed data, process stock-by-stock technical features in batches
2. Save per-batch results to temp files
3. Merge and compute cross-sectional features date-by-date
4. Save final features as float32 parquet
"""

import numpy as np
import pandas as pd
import os
import gc
import glob
import shutil
from tqdm import tqdm
from config import *


def compute_technical_features_stock(df):
    """Compute technical indicators for a single stock.

    Uses pandas rolling internally (C-optimized).
    Requires: df is sorted by trade_date and has >= SEQ_LEN + 60 rows.
    """
    df = df.sort_values("trade_date").reset_index(drop=True)
    n = len(df)
    min_len = SEQ_LEN + 80  # need enough for 60-day MA
    if n < min_len:
        return None

    close = df["close"]

    # Returns (use shift, it's fast)
    df["ret_1d"] = close.pct_change()
    df["ret_5d"] = close.pct_change(5)
    df["ret_10d"] = close.pct_change(10)
    df["ret_20d"] = close.pct_change(20)
    df["log_ret_1d"] = np.log(close / close.shift(1))
    df["log_ret_5d"] = np.log(close / close.shift(5))

    # MA deviations
    for w in [5, 10, 20, 60]:
        ma = close.rolling(w, min_periods=w).mean()
        df[f"ma_dev_{w}"] = close / ma - 1

    # Volatility
    ret = df["ret_1d"]
    for w in [5, 10, 20]:
        df[f"volatility_{w}d"] = ret.rolling(w, min_periods=w).std()

    # Volume ratio
    vol = df["vol"]
    df["vol_ratio_5"] = vol / (vol.rolling(5, min_periods=5).mean() + 1e-8)
    df["vol_ratio_20"] = vol / (vol.rolling(20, min_periods=20).mean() + 1e-8)

    # Price position
    df["high_low_ratio"] = df["high"] / (df["low"] + 1e-8) - 1
    h20 = df["high"].rolling(20, min_periods=20).max()
    l20 = df["low"].rolling(20, min_periods=20).min()
    df["price_position_20"] = (close - l20) / (h20 - l20 + 1e-8)

    # RSI
    for w in [6, 14, 24]:
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(w, min_periods=w).mean()
        loss = (-delta).clip(lower=0).rolling(w, min_periods=w).mean()
        rs = gain / (loss + 1e-8)
        df[f"rsi_{w}"] = 100 - 100 / (1 + rs)

    # MACD
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    df["macd"] = ema_12 - ema_26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # Bollinger Bands
    ma_20 = close.rolling(20, min_periods=20).mean()
    std_20 = close.rolling(20, min_periods=20).std()
    bb_up = ma_20 + 2 * std_20
    bb_lo = ma_20 - 2 * std_20
    df["boll_position"] = (close - bb_lo) / (bb_up - bb_lo + 1e-8)
    df["boll_width"] = (bb_up - bb_lo) / (ma_20 + 1e-8)

    # Amplitude
    df["amplitude"] = (df["high"] - df["low"]) / (df["pre_close"] + 1e-8)

    # Moneyflow
    mf_cols = ["buy_lg_amount", "sell_lg_amount", "buy_elg_amount", "sell_elg_amount",
               "buy_sm_amount", "sell_sm_amount", "buy_md_amount", "sell_md_amount"]
    if all(c in df.columns for c in mf_cols):
        total_trade = df[mf_cols].sum(axis=1).replace(0, np.nan)
        if "buy_lg_amount" in df.columns:
            big_net = (df["buy_lg_amount"] + df["buy_elg_amount"] -
                       df["sell_lg_amount"] - df["sell_elg_amount"])
            df["big_order_ratio"] = big_net / (total_trade + 1e-8)
        if "net_mf_amount" in df.columns:
            df["net_mf_ratio"] = df["net_mf_amount"] / (total_trade + 1e-8)

    # Turnover proxy
    if "total_mv" in df.columns:
        df["turnover_proxy"] = df["amount"] / (df["total_mv"].replace(0, np.nan) + 1e-8)

    return df


def build_features(force_rebuild=False):
    """Feature engineering pipeline - memory efficient."""
    if os.path.exists(FEATURES_PARQUET) and not force_rebuild:
        print(f"Loading cached features from {FEATURES_PARQUET}")
        return pd.read_parquet(FEATURES_PARQUET)

    if not os.path.exists(PROCESSED_PARQUET):
        from data_loader import build_processed_data
        build_processed_data()

    # Create temp dir for intermediate results
    temp_dir = os.path.join(CACHE_DIR, "temp_features")
    os.makedirs(temp_dir, exist_ok=True)

    # Process in stock-batches: read the big parquet once, but write batches to disk
    print("Reading processed data...")
    full_df = pd.read_parquet(PROCESSED_PARQUET,
                              columns=["ts_code", "trade_date", "open", "high", "low",
                                       "close", "pre_close", "vol", "amount", "vwap",
                                       "turnover_rate", "turnover_rate_f", "volume_ratio",
                                       "pe", "pb", "ps", "total_mv", "circ_mv",
                                       "buy_lg_amount", "sell_lg_amount",
                                       "buy_elg_amount", "sell_elg_amount",
                                       "buy_sm_amount", "sell_sm_amount",
                                       "buy_md_amount", "sell_md_amount",
                                       "net_mf_amount"])

    # Use float32 for memory
    for col in full_df.select_dtypes(include=[np.float64]).columns:
        full_df[col] = full_df[col].astype(np.float32)

    all_stocks = sorted(full_df["ts_code"].unique())
    total_stocks = len(all_stocks)
    batch_size = 500
    n_batches = (total_stocks + batch_size - 1) // batch_size
    print(f"Processing {total_stocks} stocks in {n_batches} batches...")

    for start in tqdm(range(0, total_stocks, batch_size), desc="Tech features per stock"):
        end = min(start + batch_size, total_stocks)
        batch_stocks = all_stocks[start:end]
        batch_df = full_df[full_df["ts_code"].isin(batch_stocks)]

        results = []
        skipped = 0
        for ts_code, group in batch_df.groupby("ts_code", sort=False):
            processed = compute_technical_features_stock(group)
            if processed is not None:
                results.append(processed)
            else:
                skipped += 1

        if results:
            batch_result = pd.concat(results, ignore_index=True)
            batch_file = os.path.join(temp_dir, f"tech_{start:05d}.parquet")
            batch_result.to_parquet(batch_file, index=False)
            del batch_result
        del batch_df, results
        gc.collect()

    del full_df
    gc.collect()

    # Phase 2: Cross-sectional features
    print("Loading batch results...")
    batch_files = sorted(glob.glob(os.path.join(temp_dir, "tech_*.parquet")))
    if not batch_files:
        raise RuntimeError("No batch files generated. Check data or increase stock length requirement.")

    chunks = []
    for f in tqdm(batch_files, desc="Reading batches"):
        chunks.append(pd.read_parquet(f))
    df = pd.concat(chunks, ignore_index=True)
    del chunks
    gc.collect()

    print(f"Technical features computed. Shape: {df.shape}")
    print("Computing cross-sectional ranks per date...")

    # CS features
    cs_features = [
        "ret_1d", "ret_5d", "ret_10d", "ret_20d",
        "volatility_5d", "volatility_10d", "volatility_20d",
        "vol_ratio_5", "vol_ratio_20",
        "ma_dev_5", "ma_dev_10", "ma_dev_20",
        "rsi_6", "rsi_14",
        "price_position_20", "amplitude",
    ]
    extra_cs = ["turnover_rate", "volume_ratio"]
    available_cs = [f for f in cs_features if f in df.columns]
    available_extra = [f for f in extra_cs if f in df.columns]

    all_dates = sorted(df["trade_date"].unique())
    cs_results = []

    for date in tqdm(all_dates, desc="CS ranks"):
        date_df = df[df["trade_date"] == date]
        if len(date_df) < 10:
            continue

        for feat in available_cs:
            date_df[f"{feat}_rank"] = date_df[feat].rank(pct=True)
        for feat in available_extra:
            date_df[f"{feat}_rank"] = date_df[feat].rank(pct=True)

        cs_results.append(date_df)

    del df
    gc.collect()

    print("Concatenating CS results...")
    result_df = pd.concat(cs_results, ignore_index=True)
    del cs_results
    gc.collect()

    # Labels
    print("Computing forward return labels...")
    result_df = result_df.sort_values(["ts_code", "trade_date"])
    g = result_df.groupby("ts_code")
    result_df["target_ret_1d"] = g["close"].shift(-1) / result_df["close"] - 1
    result_df["target_ret_5d"] = g["close"].shift(-5) / result_df["close"] - 1

    # Clean
    feature_cols = get_feature_columns(result_df)
    result_df = result_df.dropna(subset=feature_cols + ["target_ret_1d"])
    result_df = result_df.reset_index(drop=True)

    # Float32
    for col in result_df.select_dtypes(include=[np.float64]).columns:
        result_df[col] = result_df[col].astype(np.float32)

    # Save
    result_df.to_parquet(FEATURES_PARQUET, index=False)

    # Cleanup
    shutil.rmtree(temp_dir, ignore_errors=True)

    print(f"\nFeatures saved to {FEATURES_PARQUET}")
    print(f"Shape: {result_df.shape}, Features: {len(feature_cols)}")
    for f in feature_cols:
        print(f"  {f}")

    return result_df


def get_feature_columns(df):
    """Return the list of feature columns to use for modeling."""
    candidate_features = [
        "ret_1d", "ret_5d", "ret_10d", "ret_20d",
        "log_ret_1d", "log_ret_5d",
        "ma_dev_5", "ma_dev_10", "ma_dev_20", "ma_dev_60",
        "volatility_5d", "volatility_10d", "volatility_20d",
        "vol_ratio_5", "vol_ratio_20",
        "high_low_ratio", "price_position_20", "amplitude",
        "rsi_6", "rsi_14", "rsi_24",
        "macd", "macd_signal", "macd_hist",
        "boll_position", "boll_width",
        "big_order_ratio", "net_mf_ratio",
        "turnover_proxy",
        "ret_1d_rank", "ret_5d_rank", "ret_10d_rank", "ret_20d_rank",
        "volatility_5d_rank", "volatility_10d_rank", "volatility_20d_rank",
        "vol_ratio_5_rank", "vol_ratio_20_rank",
        "ma_dev_5_rank", "ma_dev_10_rank", "ma_dev_20_rank",
        "rsi_6_rank", "rsi_14_rank",
        "price_position_20_rank", "amplitude_rank",
        "turnover_rate_rank", "volume_ratio_rank",
    ]
    return [f for f in candidate_features if f in df.columns]


if __name__ == "__main__":
    df = build_features()
