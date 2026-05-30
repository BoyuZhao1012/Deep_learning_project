"""Configuration for stock prediction project."""

import os

# Paths
DATA_DIR = os.path.join(os.path.dirname(__file__), "A股数据")
DAILY_DIR = os.path.join(DATA_DIR, "daily")
METRIC_DIR = os.path.join(DATA_DIR, "metric")
MONEYFLOW_DIR = os.path.join(DATA_DIR, "moneyflow")
MARKET_DIR = os.path.join(DATA_DIR, "market")
STOCK_ST_DIR = os.path.join(DATA_DIR, "stock_st")
BASIC_CSV = os.path.join(DATA_DIR, "basic.csv")
TRADE_CAL_CSV = os.path.join(DATA_DIR, "trade_cal.csv")

# Cache
CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
os.makedirs(CACHE_DIR, exist_ok=True)
PROCESSED_PARQUET = os.path.join(CACHE_DIR, "processed_data.parquet")
FEATURES_PARQUET = os.path.join(CACHE_DIR, "features.parquet")

# Model
CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
PREDICTIONS_DIR = os.path.join(os.path.dirname(__file__), "predictions")
os.makedirs(PREDICTIONS_DIR, exist_ok=True)

# Data split (YYYYMMDD format, int)
TRAIN_START = 20190101
TRAIN_END = 20241231
VAL_START = 20250101
VAL_END = 20251231

# Sliding window
SEQ_LEN = 20          # past trading days as input
PRED_DAYS = 1         # predict next 1-day return

# Target labels: predict T+N excess return direction
# We'll predict raw return first, direction is derived from sign

# Model architecture
D_MODEL = 128         # hidden dim for GRU / Transformer
NUM_LAYERS = 2        # GRU layers / Transformer encoder layers
NHEAD = 4             # attention heads
DROPOUT = 0.1
MODEL_TYPE = "gru_attention"  # "gru_attention" or "transformer"

# Training
BATCH_SIZE = 1024
EPOCHS = 30
LR = 3e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
NUM_WORKERS = 0       # Windows: 0 avoids multiprocessing issues

# Trading strategy
INITIAL_CAPITAL = 1_000_000  # 100万
TOP_N = 20            # hold top N stocks
DAILY_SWAP = 3        # swap k stocks daily
COMMISSION = 0.0003   # 手续费万三
STAMP_TAX = 0.001     # 印花税千一（卖出）

# Device
import torch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
