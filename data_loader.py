"""Data loading and preprocessing for A-share stock data."""

import os
import pandas as pd
import numpy as np
from tqdm import tqdm
from config import *


def load_basic_info():
    """Load stock basic info and return filters."""
    df = pd.read_csv(BASIC_CSV)
    # Filter out 北交所 stocks
    df = df[df["market"] != "北交所"].copy()
    return df


def load_st_list(date_range=None):
    """Load daily ST stock lists. Returns set of (ts_code, trade_date) tuples."""
    st_dir = os.path.join(STOCK_ST_DIR)
    files = sorted(os.listdir(st_dir))
    records = []
    for f in files:
        if f.endswith(".csv"):
            df = pd.read_csv(os.path.join(st_dir, f))
            records.append(df[["ts_code", "trade_date"]])
    if records:
        st_df = pd.concat(records, ignore_index=True)
        st_df["trade_date"] = st_df["trade_date"].astype(int)
        return set(zip(st_df["ts_code"], st_df["trade_date"]))
    return set()


def load_trade_calendar():
    """Load trading calendar and return list of trade dates."""
    cal = pd.read_csv(TRADE_CAL_CSV)
    cal = cal[(cal["is_open"] == 1) & (cal["exchange"].isin(["SSE", "SZSE"]))]
    dates = sorted(cal["cal_date"].astype(int).unique())
    return dates


def load_daily_files(date_list=None):
    """Load all daily CSV files and concatenate into one DataFrame."""
    daily_files = sorted(os.listdir(DAILY_DIR))
    if date_list is not None:
        daily_files = [f for f in daily_files
                       if int(f.replace(".csv", "")) in date_list]

    dfs = []
    for f in tqdm(daily_files, desc="Loading daily files"):
        path = os.path.join(DAILY_DIR, f)
        try:
            df = pd.read_csv(path)
            dfs.append(df)
        except Exception:
            continue

    if not dfs:
        raise ValueError("No daily files loaded")

    df = pd.concat(dfs, ignore_index=True)
    df["trade_date"] = df["trade_date"].astype(int)
    return df


def load_metric_files(date_list=None):
    """Load fundamental metric data."""
    metric_files = sorted(os.listdir(METRIC_DIR))
    if date_list is not None:
        metric_files = [f for f in metric_files
                        if int(f.replace(".csv", "")) in date_list]

    dfs = []
    for f in tqdm(metric_files, desc="Loading metric files"):
        path = os.path.join(METRIC_DIR, f)
        try:
            df = pd.read_csv(path)
            dfs.append(df)
        except Exception:
            continue

    if dfs:
        df = pd.concat(dfs, ignore_index=True)
        df["trade_date"] = df["trade_date"].astype(int)
        return df
    return None


def load_moneyflow_files(date_list=None):
    """Load moneyflow data."""
    mf_files = sorted(os.listdir(MONEYFLOW_DIR))
    if date_list is not None:
        mf_files = [f for f in mf_files
                    if int(f.replace(".csv", "")) in date_list]

    dfs = []
    for f in tqdm(mf_files, desc="Loading moneyflow files"):
        path = os.path.join(MONEYFLOW_DIR, f)
        try:
            df = pd.read_csv(path)
            dfs.append(df)
        except Exception:
            continue

    if dfs:
        df = pd.concat(dfs, ignore_index=True)
        df["trade_date"] = df["trade_date"].astype(int)
        return df
    return None


def build_processed_data(force_rebuild=False):
    """Build and cache the merged dataset."""
    if os.path.exists(PROCESSED_PARQUET) and not force_rebuild:
        print(f"Loading cached data from {PROCESSED_PARQUET}")
        return pd.read_parquet(PROCESSED_PARQUET)

    print("Building processed dataset...")

    # Load basic info for filtering
    basic = load_basic_info()
    valid_codes = set(basic["ts_code"].tolist())
    del basic

    # Load all trade dates
    all_dates = load_trade_calendar()

    # Load daily data
    daily = load_daily_files(all_dates)

    # Filter valid stocks (no 北交所)
    daily = daily[daily["ts_code"].isin(valid_codes)]

    # Filter ST stocks
    st_set = load_st_list()
    if st_set:
        before = len(daily)
        daily["_key"] = list(zip(daily["ts_code"], daily["trade_date"]))
        daily = daily[~daily["_key"].isin(st_set)]
        daily = daily.drop(columns=["_key"])
        print(f"Filtered {before - len(daily)} ST stock records")

    # Load and merge metric data
    metric = load_metric_files(all_dates)
    if metric is not None:
        metric_cols = ["ts_code", "trade_date",
                       "turnover_rate", "turnover_rate_f", "volume_ratio",
                       "pe", "pe_ttm", "pb", "ps", "ps_ttm",
                       "total_share", "float_share", "total_mv", "circ_mv"]
        metric = metric[[c for c in metric_cols if c in metric.columns]]
        daily = daily.merge(metric, on=["ts_code", "trade_date"], how="left")

    # Load and merge moneyflow data
    mf = load_moneyflow_files(all_dates)
    if mf is not None:
        mf_cols = ["ts_code", "trade_date",
                   "buy_lg_amount", "sell_lg_amount",
                   "buy_elg_amount", "sell_elg_amount",
                   "buy_sm_amount", "sell_sm_amount",
                   "buy_md_amount", "sell_md_amount",
                   "net_mf_amount"]
        mf = mf[[c for c in mf_cols if c in mf.columns]]
        daily = daily.merge(mf, on=["ts_code", "trade_date"], how="left")

    # Sort for time series operations
    daily = daily.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)

    # Save cache
    daily.to_parquet(PROCESSED_PARQUET, index=False)
    print(f"Saved processed data to {PROCESSED_PARQUET}")
    print(f"Shape: {daily.shape}, Stocks: {daily['ts_code'].nunique()}, "
          f"Dates: {daily['trade_date'].nunique()}")

    return daily


def update_daily_data():
    """Incrementally update processed data with latest daily files."""
    if not os.path.exists(PROCESSED_PARQUET):
        return build_processed_data()

    existing = pd.read_parquet(PROCESSED_PARQUET)
    existing_dates = set(existing["trade_date"].unique())
    all_dates = set(load_trade_calendar())
    new_dates = all_dates - existing_dates

    if not new_dates:
        print("Data already up to date.")
        return existing

    print(f"Found {len(new_dates)} new trading dates. Updating...")

    basic = load_basic_info()
    valid_codes = set(basic["ts_code"].tolist())

    daily_new = load_daily_files(list(new_dates))
    daily_new = daily_new[daily_new["ts_code"].isin(valid_codes)]

    metric_new = load_metric_files(list(new_dates))
    if metric_new is not None:
        metric_cols = ["ts_code", "trade_date",
                       "turnover_rate", "turnover_rate_f", "volume_ratio",
                       "pe", "pe_ttm", "pb", "ps", "ps_ttm",
                       "total_share", "float_share", "total_mv", "circ_mv"]
        metric_new = metric_new[[c for c in metric_cols if c in metric_new.columns]]
        daily_new = daily_new.merge(metric_new, on=["ts_code", "trade_date"], how="left")

    mf_new = load_moneyflow_files(list(new_dates))
    if mf_new is not None:
        mf_cols = ["ts_code", "trade_date",
                   "buy_lg_amount", "sell_lg_amount",
                   "buy_elg_amount", "sell_elg_amount",
                   "buy_sm_amount", "sell_sm_amount",
                   "buy_md_amount", "sell_md_amount",
                   "net_mf_amount"]
        mf_new = mf_new[[c for c in mf_cols if c in mf_new.columns]]
        daily_new = daily_new.merge(mf_new, on=["ts_code", "trade_date"], how="left")

    updated = pd.concat([existing, daily_new], ignore_index=True)
    updated = updated.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    updated.to_parquet(PROCESSED_PARQUET, index=False)
    print(f"Updated. New shape: {updated.shape}")
    return updated


if __name__ == "__main__":
    df = build_processed_data()
    print(df.head())
    print(df.columns.tolist())
