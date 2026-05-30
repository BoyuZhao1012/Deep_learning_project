"""Historical backtest with realistic trading constraints.

Key optimizations:
- Pre-processes all stock time series once for O(1) lookup
- Batch inference: one forward pass per trading day
- Supports T+1 settlement, commission, stamp tax
"""

import os
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from config import *
from model import get_model


def load_market_benchmark():
    """Load market index data for benchmark comparison."""
    benches = {}
    for name, fname in [("000300.SH", "000300.SH.csv"),
                         ("000001.SH", "000001.SH.csv")]:
        path = os.path.join(MARKET_DIR, fname)
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["trade_date"] = df["trade_date"].astype(int)
            df = df.sort_values("trade_date")
            df["cum_ret"] = (1 + df["pct_chg"] / 100).cumprod()
            benches[name] = df
    return benches


def build_stock_series(df, feature_cols):
    """Pre-process: group by stock, sort by date, store as contiguous arrays.

    Returns:
        stock_data: {ts_code: {"features": np.array, "dates": np.array, "close": np.array}}
        date_to_idx: {ts_code: {date: array_index}} for fast lookup
    """
    print("Building stock time series index...")
    stock_data = {}
    grouped = df.groupby("ts_code")

    for ts_code, group in tqdm(grouped, desc="Indexing stocks"):
        group = group.sort_values("trade_date")
        if len(group) < SEQ_LEN + 2:
            continue

        features = group[feature_cols].values.astype(np.float32)
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        dates = group["trade_date"].values
        close = group["close"].values.astype(np.float32)

        stock_data[ts_code] = {
            "features": features,   # [T, n_features]
            "dates": dates,          # [T]
            "close": close,          # [T]
        }

    print(f"  Indexed {len(stock_data)} stocks")
    return stock_data


def predict_daily_scores(model, stock_data, feature_cols, target_date, device):
    """Batch predict scores for all stocks given data up to target_date-1.

    Uses the last available date <= target_date as input.
    The prediction is for the return on the NEXT trading day.
    """
    model.eval()
    batch_features = []
    batch_stocks = []

    for ts_code, data in stock_data.items():
        dates = data["dates"]
        features = data["features"]

        # Find last date <= target_date (we use data up to this date)
        mask = dates <= target_date
        valid_len = mask.sum()
        if valid_len < SEQ_LEN:
            continue

        # Extract last SEQ_LEN days up to the last valid date
        recent = features[valid_len - SEQ_LEN:valid_len]

        # Per-window z-score normalization
        mean = recent.mean(axis=0, keepdims=True)
        std = recent.std(axis=0, keepdims=True) + 1e-8
        recent = (recent - mean) / std

        batch_features.append(recent)
        batch_stocks.append(ts_code)

    if not batch_features:
        return {}

    # Batch inference
    x = torch.from_numpy(np.stack(batch_features)).to(device)  # [B, seq_len, n_feat]
    with torch.no_grad():
        scores = model(x).cpu().numpy()

    return dict(zip(batch_stocks, scores))


def run_backtest(checkpoint_path=None, model_type=None, date_start=None, date_end=None):
    """Run historical backtest simulation."""
    from features import build_features, get_feature_columns

    print("Loading features...")
    df = build_features()
    feature_cols = get_feature_columns(df)
    n_features = len(feature_cols)
    print(f"Using {n_features} features")

    # Load model
    if checkpoint_path is None:
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{model_type or MODEL_TYPE}_best.pt")
    if not os.path.exists(checkpoint_path):
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{model_type or MODEL_TYPE}_last.pt")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError("No checkpoint found. Train the model first.")

    ckpt = torch.load(checkpoint_path, map_location=DEVICE)
    model_type = ckpt.get("model_type", model_type or MODEL_TYPE)
    model = get_model(n_features, model_type).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    if date_start is None:
        date_start = VAL_START
    if date_end is None:
        date_end = VAL_END

    # Build efficient stock index
    stock_data = build_stock_series(df, feature_cols)

    # Get all trade dates in backtest period
    all_dates = sorted(df[(df["trade_date"] >= date_start) &
                          (df["trade_date"] <= date_end)]["trade_date"].unique())
    print(f"Backtest period: {all_dates[0]} ~ {all_dates[-1]}, {len(all_dates)} trading days")

    # Get market prices for each date (for execution)
    date_prices = {}
    for date in all_dates:
        date_df = df[df["trade_date"] == date][["ts_code", "close"]].dropna()
        date_prices[date] = dict(zip(date_df["ts_code"], date_df["close"]))

    # Pre-generate all predictions
    print("Generating daily predictions (batch inference)...")
    daily_predictions = {}
    for date in tqdm(all_dates, desc="Predicting"):
        daily_predictions[date] = predict_daily_scores(
            model, stock_data, feature_cols, date, DEVICE
        )

    # === Trading Simulation ===
    cash = INITIAL_CAPITAL
    holdings = {}  # {ts_code: shares}
    portfolio_values = []
    trade_log = []

    for i, date in enumerate(tqdm(all_dates, desc="Simulating")):
        scores = daily_predictions[date]
        prices = date_prices.get(date, {})
        if not scores or not prices:
            continue

        # Combine scores with prices
        available = {}
        for code, score in scores.items():
            if code in prices:
                available[code] = (score, prices[code])

        if not available:
            continue

        # === Step 1: Sell lowest-k held stocks ===
        if i > 0 and len(holdings) >= TOP_N:
            held_scored = []
            for code in holdings:
                if code in available:
                    held_scored.append((code, available[code][0]))
                else:
                    held_scored.append((code, -1e9))

            held_scored.sort(key=lambda x: x[1])
            to_sell_codes = set(code for code, _ in held_scored[:DAILY_SWAP])

            new_holdings = {}
            for code, shares in holdings.items():
                if code in to_sell_codes:
                    price = available.get(code, (0, 0))[1]
                    if price > 0:
                        sell_value = shares * price * (1 - COMMISSION - STAMP_TAX)
                        cash += sell_value
                        trade_log.append({
                            "date": date, "ts_code": code, "action": "SELL",
                            "price": price, "shares": shares, "value": sell_value,
                        })
                else:
                    new_holdings[code] = shares
            holdings = new_holdings

        # === Step 2: Buy highest-k new stocks ===
        n_to_buy = TOP_N - len(holdings)

        if n_to_buy > 0 and cash > 0:
            held_set = set(holdings.keys())
            buy_candidates = [(c, s, p) for c, (s, p) in available.items()
                              if c not in held_set]
            buy_candidates.sort(key=lambda x: x[1], reverse=True)
            to_buy = buy_candidates[:n_to_buy]

            if to_buy:
                budget_per_stock = cash / len(to_buy) * (1 - COMMISSION)

                for code, score, price in to_buy:
                    if price <= 0 or budget_per_stock <= 0:
                        continue
                    shares = int(budget_per_stock / price / 100) * 100
                    if shares >= 100:
                        cost = shares * price * (1 + COMMISSION)
                        if cost <= cash:
                            cash -= cost
                            holdings[code] = shares
                            trade_log.append({
                                "date": date, "ts_code": code, "action": "BUY",
                                "price": price, "shares": shares, "value": cost,
                            })

        # Ensure full position (满仓): buy more if cash remains
        if cash > 5000 and holdings:
            extra_budget = cash * 0.8  # keep some buffer
            held_scored = [(c, available.get(c, (0, 0))[0]) for c in holdings]
            held_scored.sort(key=lambda x: x[1], reverse=True)
            for code, _ in held_scored:
                price = available.get(code, (0, 0))[1]
                if price > 0:
                    extra_shares = int(extra_budget / len(held_scored) / price / 100) * 100
                    if extra_shares >= 100:
                        cost = extra_shares * price * (1 + COMMISSION)
                        if cost <= cash:
                            cash -= cost
                            holdings[code] += extra_shares

        # === Step 3: Mark to market ===
        position_value = 0
        for code, shares in holdings.items():
            price = available.get(code, (0, 0))[1]
            position_value += shares * price

        total_value = cash + position_value
        portfolio_values.append({
            "date": date, "value": total_value, "cash": cash,
            "position": position_value,
        })

    # === Performance Metrics ===
    pv_df = pd.DataFrame(portfolio_values)
    if len(pv_df) < 2:
        print("Not enough data for performance calculation.")
        return None

    daily_rets = []
    for i in range(1, len(pv_df)):
        ret = pv_df["value"].iloc[i] / pv_df["value"].iloc[i-1] - 1
        daily_rets.append({"date": pv_df["date"].iloc[i], "return": ret})
    ret_df = pd.DataFrame(daily_rets)
    trade_df = pd.DataFrame(trade_log)

    total_days = len(daily_rets)
    total_return = pv_df["value"].iloc[-1] / pv_df["value"].iloc[0] - 1
    ann_return = (1 + total_return) ** (252 / total_days) - 1 if total_days > 0 else 0

    # Sharpe
    if len(ret_df) > 1:
        daily_rf = 0.015 / 252
        excess = ret_df["return"].values - daily_rf
        sharpe = excess.mean() / (excess.std() + 1e-8) * np.sqrt(252)
    else:
        sharpe = 0

    # Max drawdown
    values = pv_df["value"].values
    peak = np.maximum.accumulate(values)
    drawdown = (values - peak) / peak
    max_drawdown = drawdown.min()

    # Print results
    print("\n" + "=" * 60)
    print("BACKTEST RESULTS")
    print("=" * 60)
    print(f"  Period:            {all_dates[0]} ~ {all_dates[-1]}")
    print(f"  Trading Days:      {total_days}")
    print(f"  Total Return:      {total_return*100:.2f}%")
    print(f"  Annualized Return: {ann_return*100:.2f}%")
    print(f"  Sharpe Ratio:      {sharpe:.4f}")
    print(f"  Max Drawdown:      {max_drawdown*100:.2f}%")
    print(f"  Total Trades:      {len(trade_df)}")
    print(f"  Final Value:       {pv_df['value'].iloc[-1]:,.2f}")

    # Benchmark comparison
    benches = load_market_benchmark()
    for name, bench_df in benches.items():
        bench_period = bench_df[(bench_df["trade_date"] >= date_start) &
                                (bench_df["trade_date"] <= date_end)]
        if len(bench_period) > 1:
            bench_ret = bench_period["cum_ret"].iloc[-1] / bench_period["cum_ret"].iloc[0] - 1
            bench_ann = (1 + bench_ret) ** (252 / len(bench_period)) - 1
            print(f"  {name} Return:     {bench_ret*100:.2f}% (Ann: {bench_ann*100:.2f}%)")

    # Save
    os.makedirs("results", exist_ok=True)
    pv_df.to_csv("results/portfolio_value.csv", index=False)
    ret_df.to_csv("results/daily_returns.csv", index=False)
    trade_df.to_csv("results/trade_log.csv", index=False)
    print(f"\nResults saved to results/")

    return {
        "total_return": total_return,
        "ann_return": ann_return,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "portfolio_values": pv_df,
        "daily_returns": ret_df,
        "trade_log": trade_df,
    }


if __name__ == "__main__":
    import sys
    ckpt = sys.argv[1] if len(sys.argv) > 1 else None
    mt = sys.argv[2] if len(sys.argv) > 2 else None
    run_backtest(ckpt, mt)
