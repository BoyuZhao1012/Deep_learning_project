"""Quick out-of-sample test on May 27->28 data (not in training)."""
import pandas as pd, numpy as np, torch, os
from scipy.stats import pearsonr, spearmanr
from config import *
from model import get_model

print("Loading model...")
feature_cols = [
    'ret_1d','ret_5d','ret_10d','ret_20d','log_ret_1d','log_ret_5d',
    'ma_dev_5','ma_dev_10','ma_dev_20','ma_dev_60',
    'volatility_5d','volatility_10d','volatility_20d',
    'vol_ratio_5','vol_ratio_20','high_low_ratio','price_position_20','amplitude',
    'rsi_6','rsi_14','rsi_24','macd','macd_signal','macd_hist',
    'boll_position','boll_width','big_order_ratio','net_mf_ratio','turnover_proxy',
    'ret_1d_rank','ret_5d_rank','ret_10d_rank','ret_20d_rank',
    'volatility_5d_rank','volatility_10d_rank','volatility_20d_rank',
    'vol_ratio_5_rank','vol_ratio_20_rank',
    'ma_dev_5_rank','ma_dev_10_rank','ma_dev_20_rank',
    'rsi_6_rank','rsi_14_rank','price_position_20_rank','amplitude_rank',
    'turnover_rate_rank','volume_ratio_rank',
]

ckpt = torch.load(CHECKPOINT_DIR + '/gru_attention_best.pt', map_location=DEVICE, weights_only=False)
model = get_model(len(feature_cols), 'gru_attention').to(DEVICE)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

# Build per-stock arrays (fast, using backtest-style pre-indexing)
print("Loading features and building index...")
df = pd.read_parquet(FEATURES_PARQUET)
# Only need stocks that have data on the last cached date
last_date = df['trade_date'].max()
print(f"Last cached date: {last_date}")

# Pre-build per-stock arrays
stock_data = {}
for ts_code, group in df.groupby("ts_code"):
    group = group.sort_values("trade_date")
    if len(group) < SEQ_LEN:
        continue
    features = group[feature_cols].values.astype(np.float32)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    dates = group["trade_date"].values
    stock_data[ts_code] = {"features": features, "dates": dates}

print(f"Indexed {len(stock_data)} stocks")

# Batch predict: use last 20 days up to last cached date
batch_features = []
batch_stocks = []
for ts_code, data in stock_data.items():
    dates = data["dates"]
    features = data["features"]
    # Find data up to last_date
    mask = dates <= last_date
    valid_len = mask.sum()
    if valid_len < SEQ_LEN:
        continue
    recent = features[valid_len - SEQ_LEN:valid_len]
    mean = recent.mean(axis=0, keepdims=True)
    std = recent.std(axis=0, keepdims=True) + 1e-8
    recent = (recent - mean) / std
    batch_features.append(recent)
    batch_stocks.append(ts_code)

x = torch.from_numpy(np.stack(batch_features)).to(DEVICE)
with torch.no_grad():
    scores = model(x).cpu().numpy()

pred_df = pd.DataFrame({"ts_code": batch_stocks, "score": scores})
pred_df = pred_df.sort_values("score", ascending=False).reset_index(drop=True)

# Load actual prices for verification
daily_27 = pd.read_csv(DAILY_DIR + "/20260527.csv")
daily_28 = pd.read_csv(DAILY_DIR + "/20260528.csv")

price_27 = daily_27.set_index("ts_code")["close"]
price_28 = daily_28.set_index("ts_code")["close"]

pred_df["close_27"] = pred_df["ts_code"].map(price_27)
pred_df["close_28"] = pred_df["ts_code"].map(price_28)
pred_df = pred_df.dropna(subset=["close_27", "close_28"])
pred_df["actual_ret"] = pred_df["close_28"] / pred_df["close_27"] - 1

valid = pred_df.dropna(subset=["score", "actual_ret"])
ic, p_ic = pearsonr(valid["score"], valid["actual_ret"])
rank_ic, p_rank = spearmanr(valid["score"], valid["actual_ret"])
dir_acc = (np.sign(valid["score"]) == np.sign(valid["actual_ret"])).mean()

print(f"\n{'='*50}")
print(f"TRUE OUT-OF-SAMPLE TEST (predict 5/27->5/28 return)")
print(f"Model trained on data up to 2026-05-26")
print(f"{'='*50}")
print(f"Stocks tested: {len(valid)}")
print(f"IC (Pearson):  {ic:.6f}  (p={p_ic:.6f})")
print(f"Rank IC:       {rank_ic:.6f}  (p={p_rank:.6f})")
print(f"Direction Acc: {dir_acc:.4f}")
print(f"Top-20 stocks avg actual return:  {valid.head(20)['actual_ret'].mean()*100:.2f}%")
print(f"Bottom-20 stocks avg actual return: {valid.tail(20)['actual_ret'].mean()*100:.2f}%")
print(f"Spread (Top-Bottom): {valid.head(20)['actual_ret'].mean()*100 - valid.tail(20)['actual_ret'].mean()*100:.2f}%")
