"""Generate daily predictions for the trading competition.

Usage:
    python predict.py                          # Predict for latest date
    python predict.py 20260601                 # Predict for specific date
    python predict.py --top 20 --swap 3         # With custom strategy params

Output:
    predictions/latest_predictions.csv    # Sorted by score (best first)
    predictions/<date>_signals.csv        # Full predictions for that date
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
from config import *
from model import get_model
from features import build_features, get_feature_columns
from data_loader import update_daily_data


def generate_predictions(model, feature_cols, target_date):
    """Generate prediction scores for all stocks on a given date.

    Uses data up to (but not including) target_date for features.
    The prediction is for the return ON target_date.

    Args:
        model: trained model
        feature_cols: list of feature column names
        target_date: int (YYYYMMDD), the trading day to predict for

    Returns:
        DataFrame with columns: ts_code, score, plus basic info
    """
    from data_loader import load_basic_info, load_trade_calendar

    df = build_features()

    # Get the most recent trading date BEFORE target_date
    all_dates = sorted(df["trade_date"].unique())
    dates_before = [d for d in all_dates if d < target_date]
    if not dates_before:
        raise ValueError(f"No data available before {target_date}")

    last_date = dates_before[-1]
    print(f"Using data up to {last_date} to predict for {target_date}")

    # Get all stocks available on last_date
    last_df = df[df["trade_date"] == last_date].copy()

    # Load basic info for stock names
    basic = load_basic_info()
    name_map = dict(zip(basic["ts_code"], basic["name"]))

    model.eval()
    predictions = []

    for _, row in last_df.iterrows():
        ts_code = row["ts_code"]

        # Get historical time series for this stock
        stock_df = df[(df["ts_code"] == ts_code) &
                      (df["trade_date"] <= last_date)].sort_values("trade_date")

        if len(stock_df) < SEQ_LEN + 2:
            continue

        # Extract last SEQ_LEN days
        recent = stock_df.iloc[-SEQ_LEN:]
        features = recent[feature_cols].values.astype(np.float32)

        # NaN-safe
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

        # Per-window normalize
        mean = features.mean(axis=0, keepdims=True)
        std = features.std(axis=0, keepdims=True) + 1e-8
        features = (features - mean) / std

        # Predict
        x = torch.from_numpy(features).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            score = model(x).item()

        predictions.append({
            "ts_code": ts_code,
            "name": name_map.get(ts_code, ""),
            "score": score,
            "last_close": row.get("close", np.nan),
        })

    pred_df = pd.DataFrame(predictions)
    if len(pred_df) == 0:
        return pred_df

    # Sort by score descending (higher = better expected return)
    pred_df = pred_df.sort_values("score", ascending=False).reset_index(drop=True)

    # === Filter ST stocks ===
    from data_loader import load_st_list, load_basic_info
    st_set = load_st_list()
    # Get ST stocks on or near target_date
    st_codes = set()
    for code, date in st_set:
        if abs(int(date) - int(target_date)) <= 30:
            st_codes.add(code)
    # Also filter北交所
    basic = load_basic_info()
    bj_codes = set(basic[basic["market"] == "北交所"]["ts_code"])
    # Also filter stocks with ST in name
    exclude = st_codes | bj_codes
    n_before = len(pred_df)
    pred_df = pred_df[~pred_df["ts_code"].isin(exclude)]
    # Also filter names containing ST
    pred_df = pred_df[~pred_df["name"].str.contains(r'^\*?ST', na=False)]
    print(f"Filtered {n_before - len(pred_df)} ST/BJ stocks out of {n_before}")

    pred_df["rank"] = range(1, len(pred_df) + 1)

    return pred_df


def get_trading_signals(pred_df, current_holdings=None, top_n=TOP_N, daily_swap=DAILY_SWAP):
    """Generate buy/sell signals from predictions.

    Args:
        pred_df: DataFrame from generate_predictions()
        current_holdings: list of currently held ts_codes
        top_n: number of stocks to hold
        daily_swap: number of stocks to swap per day

    Returns:
        dict with "buy": [ts_codes to buy], "sell": [ts_codes to sell]
    """
    if current_holdings is None:
        # Day 1: buy top N
        return {
            "buy": pred_df.head(top_n)["ts_code"].tolist(),
            "sell": [],
        }

    # Score current holdings
    held_scores = []
    for code in current_holdings:
        match = pred_df[pred_df["ts_code"] == code]
        if len(match) > 0:
            held_scores.append((code, match.iloc[0]["score"]))
        else:
            held_scores.append((code, -1e9))

    # Sell lowest k
    held_scores.sort(key=lambda x: x[1])
    to_sell = [code for code, _ in held_scores[:daily_swap]]

    # Buy top k not already held
    held_set = set(current_holdings) - set(to_sell)
    available = pred_df[~pred_df["ts_code"].isin(held_set)]
    to_buy = available.head(daily_swap)["ts_code"].tolist()

    return {"buy": to_buy, "sell": to_sell}


def main():
    parser = argparse.ArgumentParser(description="Generate daily trading signals")
    parser.add_argument("date", nargs="?", default=None,
                        help="Target date (YYYYMMDD), default: latest available + 1")
    parser.add_argument("--checkpoint", "-c", default=None,
                        help="Model checkpoint path")
    parser.add_argument("--top", "-n", type=int, default=TOP_N,
                        help=f"Number of stocks to hold (default: {TOP_N})")
    parser.add_argument("--swap", "-k", type=int, default=DAILY_SWAP,
                        help=f"Number of stocks to swap daily (default: {DAILY_SWAP})")
    parser.add_argument("--holdings", default=None,
                        help="Comma-separated list of currently held ts_codes")
    parser.add_argument("--output", "-o", default=None,
                        help="Output file path")
    parser.add_argument("--update", action="store_true",
                        help="Update data before predicting")
    args = parser.parse_args()

    # Update data if requested
    if args.update:
        print("Updating data with latest files...")
        from data_loader import build_processed_data
        build_processed_data(force_rebuild=True)
        from features import build_features
        build_features(force_rebuild=True)

    # Determine target date
    if args.date:
        target_date = int(args.date)
    else:
        df = build_features()
        all_dates = sorted(df["trade_date"].unique())
        # Predict for the day after the latest available date
        # (during competition, this would be tomorrow's trading day)
        target_date = all_dates[-1]

    print(f"Target date: {target_date}")

    # Load model
    if args.checkpoint:
        checkpoint_path = args.checkpoint
    else:
        # Try best first, then last
        for fname in [f"{MODEL_TYPE}_best.pt", f"{MODEL_TYPE}_last.pt"]:
            p = os.path.join(CHECKPOINT_DIR, fname)
            if os.path.exists(p):
                checkpoint_path = p
                break
        else:
            print("ERROR: No checkpoint found. Train the model first.")
            sys.exit(1)

    ckpt = torch.load(checkpoint_path, map_location=DEVICE)
    feature_cols = ckpt.get("feature_cols", [])
    model_type = ckpt.get("model_type", MODEL_TYPE)

    if not feature_cols:
        from features import get_feature_columns
        df = build_features()
        feature_cols = get_feature_columns(df)

    n_features = len(feature_cols)
    print(f"Model: {model_type}, features: {n_features}")

    model = get_model(n_features, model_type).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])

    # Generate predictions
    pred_df = generate_predictions(model, feature_cols, target_date)

    if len(pred_df) == 0:
        print("No predictions generated.")
        return

    # Parse holdings
    holdings = None
    if args.holdings:
        holdings = [h.strip() for h in args.holdings.split(",")]

    # Generate signals
    signals = get_trading_signals(pred_df, holdings, args.top, args.swap)

    # Output
    print("\n" + "=" * 60)
    print(f"PREDICTIONS FOR {target_date}")
    print("=" * 60)
    print(f"\nTop {args.top} stocks:")
    for _, row in pred_df.head(args.top).iterrows():
        print(f"  {row['rank']:3d}. {row['ts_code']} {row['name']:8s}  "
              f"score={row['score']:.6f}  close={row['last_close']:.2f}")

    if holdings:
        print(f"\nCurrent holdings: {holdings}")
    print(f"\n>>> SELL: {signals['sell']}")
    print(f">>> BUY:  {signals['buy']}")

    # Save
    output_file = args.output or os.path.join(
        PREDICTIONS_DIR, f"{target_date}_signals.csv"
    )
    pred_df.to_csv(output_file, index=False)

    # Also save as latest
    latest_file = os.path.join(PREDICTIONS_DIR, "latest_predictions.csv")
    pred_df.to_csv(latest_file, index=False)

    print(f"\nPredictions saved to {output_file}")
    print(f"Latest predictions: {latest_file}")


if __name__ == "__main__":
    main()
