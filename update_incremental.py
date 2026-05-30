"""Fast incremental update for daily competition use.

1. Add new daily files to processed data (fast)
2. Append new features to cache (fast)
3. Resume training for a few epochs (fast)
4. Generate predictions for next trading day
"""

import os, sys, glob, shutil, gc
import numpy as np, pandas as pd
from tqdm import tqdm
from config import *
from model import get_model, get_loss_fn, PearsonCorrLoss
from dataset import get_dataloaders


def step1_update_data():
    """Add new daily files to processed_data.parquet."""
    if not os.path.exists(PROCESSED_PARQUET):
        from data_loader import build_processed_data
        return build_processed_data()

    existing = pd.read_parquet(PROCESSED_PARQUET)
    existing_dates = set(existing["trade_date"].unique())

    daily_files = sorted(os.listdir(DAILY_DIR))
    new_dates = [int(f.replace(".csv", "")) for f in daily_files
                 if int(f.replace(".csv", "")) not in existing_dates]

    if not new_dates:
        print("Data already up to date.")
        return existing

    print(f"Adding {len(new_dates)} new dates: {new_dates}")
    from data_loader import load_basic_info
    basic = load_basic_info()
    valid_codes = set(basic[basic["market"] != "北交所"]["ts_code"])

    new_dfs = []
    for d in new_dates:
        df = pd.read_csv(os.path.join(DAILY_DIR, f"{d}.csv"))
        df = df[df["ts_code"].isin(valid_codes)]

        # Merge metric
        mf_path = os.path.join(METRIC_DIR, f"{d}.csv")
        if os.path.exists(mf_path):
            mf = pd.read_csv(mf_path)
            cols = [c for c in ["ts_code","trade_date","turnover_rate","turnover_rate_f",
                    "volume_ratio","pe","pe_ttm","pb","ps","ps_ttm",
                    "total_share","float_share","total_mv","circ_mv"] if c in mf.columns]
            df = df.merge(mf[cols], on=["ts_code","trade_date"], how="left")

        # Merge moneyflow
        flow_path = os.path.join(MONEYFLOW_DIR, f"{d}.csv")
        if os.path.exists(flow_path):
            fl = pd.read_csv(flow_path)
            cols = [c for c in ["ts_code","trade_date","buy_lg_amount","sell_lg_amount",
                    "buy_elg_amount","sell_elg_amount","buy_sm_amount","sell_sm_amount",
                    "buy_md_amount","sell_md_amount","net_mf_amount"] if c in fl.columns]
            df = df.merge(fl[cols], on=["ts_code","trade_date"], how="left")

        df["trade_date"] = df["trade_date"].astype(int)
        new_dfs.append(df)

    updated = pd.concat([existing] + new_dfs, ignore_index=True)
    updated = updated.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    updated.to_parquet(PROCESSED_PARQUET, index=False)
    print(f"Updated. Shape: {updated.shape}")
    return updated


def step2_update_features():
    """Incrementally add features for new dates.

    Strategy: compute technical features for ALL stocks (only new dates),
    then recompute CS ranks for new dates, append to existing features.
    """
    if not os.path.exists(FEATURES_PARQUET):
        from features import build_features
        return build_features(force_rebuild=True)

    import features as feat_module

    existing = pd.read_parquet(FEATURES_PARQUET)
    existing_dates = set(existing["trade_date"].unique())
    processed = pd.read_parquet(PROCESSED_PARQUET)
    all_dates = sorted(processed["trade_date"].unique())
    new_dates = [d for d in all_dates if d not in existing_dates]

    if not new_dates:
        print("Features already up to date.")
        return existing

    print(f"Computing features for {len(new_dates)} new dates...")

    # For each new date, load the most recent data for all stocks
    feature_cols = feat_module.get_feature_columns(existing)

    new_rows = []
    for d in tqdm(new_dates, desc="New date features"):
        # Get all stocks available on this date
        date_df = processed[processed["trade_date"] == d].copy()
        stocks = date_df["ts_code"].unique()

        for ts_code in stocks:
            # Get full history up to this date
            stock_data = processed[(processed["ts_code"] == ts_code) &
                                    (processed["trade_date"] <= d)].sort_values("trade_date")
            if len(stock_data) < SEQ_LEN + 80:
                continue
            # Compute technical features for just the last row
            processed_stock = feat_module.compute_technical_features_stock(stock_data)
            new_rows.append(processed_stock[processed_stock["trade_date"] == d])

    if not new_rows:
        print("No new features computed.")
        return existing

    new_df = pd.concat(new_rows, ignore_index=True)

    # Compute CS ranks for new dates
    cs_features = ["ret_1d","ret_5d","ret_10d","ret_20d",
                   "volatility_5d","volatility_10d","volatility_20d",
                   "vol_ratio_5","vol_ratio_20","ma_dev_5","ma_dev_10","ma_dev_20",
                   "rsi_6","rsi_14","price_position_20","amplitude"]
    extra_cs = ["turnover_rate","volume_ratio"]
    available_cs = [f for f in cs_features if f in new_df.columns]
    available_extra = [f for f in extra_cs if f in new_df.columns]

    for d in new_dates:
        mask = new_df["trade_date"] == d
        if mask.sum() < 10:
            continue
        for f in available_cs:
            new_df.loc[mask, f"{f}_rank"] = new_df.loc[mask, f].rank(pct=True).values
        for f in available_extra:
            new_df.loc[mask, f"{f}_rank"] = new_df.loc[mask, f].rank(pct=True).values

    # Compute labels
    new_df = new_df.sort_values(["ts_code", "trade_date"])
    grouped = new_df.groupby("ts_code")
    new_df["target_ret_1d"] = grouped["close"].shift(-1) / new_df["close"] - 1
    new_df["target_ret_5d"] = grouped["close"].shift(-5) / new_df["close"] - 1

    # Merge with existing
    combined = pd.concat([existing, new_df], ignore_index=True)
    combined = combined.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)

    # Float32
    for col in combined.select_dtypes(include=[np.float64]).columns:
        combined[col] = combined[col].astype(np.float32)

    combined.to_parquet(FEATURES_PARQUET, index=False)
    print(f"Features updated. Shape: {combined.shape}")
    return combined


def step3_incremental_train(epochs=5):
    """Resume from last checkpoint and train for a few more epochs."""
    checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{MODEL_TYPE}_last.pt")
    if not os.path.exists(checkpoint_path):
        from train import train
        return train()

    import torch
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
    from features import build_features, get_feature_columns

    print(f"Incremental training for {epochs} epochs...")
    df = build_features()
    feature_cols = get_feature_columns(df)
    train_loader, val_loader = get_dataloaders(df, feature_cols, train_stocks=1000, val_stocks=1000)

    ckpt = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    model = get_model(len(feature_cols), MODEL_TYPE).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])

    loss_fn = get_loss_fn("combined")
    pearson_loss = PearsonCorrLoss()
    optimizer = AdamW(model.parameters(), lr=LR * 0.3, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2, eta_min=1e-6)
    from train import validate

    best_ic = -1.0
    for epoch in range(epochs):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        epoch_loss = 0.0
        for features, targets in pbar:
            features, targets = features.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(features)
            loss = loss_fn(outputs, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            epoch_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        scheduler.step()

        val_metrics = validate(model, val_loader, loss_fn, pearson_loss)
        print(f"  val_loss={val_metrics['loss']:.4f} val_ic={val_metrics['ic']:.4f} "
              f"val_rank_ic={val_metrics['rank_ic']:.4f}")

        if val_metrics["ic"] > best_ic:
            best_ic = val_metrics["ic"]
            torch.save({"model_state_dict": model.state_dict(), "feature_cols": feature_cols,
                        "model_type": MODEL_TYPE, "n_features": len(feature_cols)},
                       os.path.join(CHECKPOINT_DIR, f"{MODEL_TYPE}_best.pt"))

    torch.save({"model_state_dict": model.state_dict(), "feature_cols": feature_cols,
                "model_type": MODEL_TYPE, "n_features": len(feature_cols)}, checkpoint_path)
    print(f"Incremental training complete. Val IC: {val_metrics['ic']:.4f}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs (default: 5)")
    args = parser.parse_args()

    print("=" * 50)
    print("Step 1: Updating data...")
    print("=" * 50)
    step1_update_data()

    print("\n" + "=" * 50)
    print("Step 2: Updating features...")
    print("=" * 50)
    step2_update_features()

    print("\n" + "=" * 50)
    print("Step 3: Incremental training...")
    print("=" * 50)
    step3_incremental_train(epochs=args.epochs)

    print("\nDone. Run 'python predict.py' to generate trading signals.")


if __name__ == "__main__":
    main()
