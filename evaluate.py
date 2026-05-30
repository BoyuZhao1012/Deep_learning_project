"""Evaluation: IC, ICIR, direction accuracy on train/val sets."""

import os
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from config import *
from model import get_model
from dataset import StockDataset
from train import compute_ic, compute_rank_ic, compute_direction_accuracy


def evaluate_on_dataset(model, dataset, batch_size=2048):
    """Generate predictions for an entire dataset and compute metrics."""
    model.eval()
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS,
        pin_memory=True if DEVICE.type == "cuda" else False,
    )

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for features, targets in tqdm(dataloader, desc="Evaluating"):
            features = features.to(DEVICE)
            outputs = model(features)
            all_preds.extend(outputs.cpu().numpy().tolist())
            all_targets.extend(targets.numpy().tolist())

    preds = np.array(all_preds)
    targets = np.array(all_targets)

    # Clean
    mask = ~(np.isnan(preds) | np.isnan(targets) | np.isinf(preds) | np.isinf(targets))
    preds = preds[mask]
    targets = targets[mask]

    return preds, targets


def compute_icir(ic_series):
    """ICIR = mean(IC) / std(IC)."""
    ic_arr = np.array(ic_series)
    ic_arr = ic_arr[~np.isnan(ic_arr)]
    if len(ic_arr) < 2:
        return 0.0, 0.0
    return ic_arr.mean(), ic_arr.mean() / (ic_arr.std() + 1e-8)


def compute_daily_ic(dataset, preds):
    """Compute IC per trading day for ICIR calculation."""
    # Reconstruct dates for each sample
    samples = dataset.samples
    daily_preds = {}
    daily_targets = {}

    for i, (ts_code, end_idx) in enumerate(samples):
        date = dataset.stock_data[ts_code]["dates"][end_idx]
        target = dataset.stock_data[ts_code]["targets"][end_idx]
        pred = preds[i]

        if date not in daily_preds:
            daily_preds[date] = []
            daily_targets[date] = []

        daily_preds[date].append(pred)
        daily_targets[date].append(target)

    daily_ics = {}
    for date in sorted(daily_preds.keys()):
        p = np.array(daily_preds[date])
        t = np.array(daily_targets[date])
        mask = ~(np.isnan(p) | np.isnan(t) | np.isinf(p) | np.isinf(t))
        if mask.sum() >= 10:
            daily_ics[date] = np.corrcoef(p[mask], t[mask])[0, 1]

    return daily_ics


def evaluate(checkpoint_path=None, model_type=None):
    """Full evaluation pipeline."""
    from features import build_features, get_feature_columns

    print("Loading features...")
    df = build_features()
    feature_cols = get_feature_columns(df)
    n_features = len(feature_cols)

    # Load model
    if checkpoint_path is None:
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{model_type or MODEL_TYPE}_best.pt")

    if not os.path.exists(checkpoint_path):
        # Try last checkpoint
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{model_type or MODEL_TYPE}_last.pt")

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"No checkpoint found. Train the model first.")

    ckpt = torch.load(checkpoint_path, map_location=DEVICE)
    model_type = ckpt.get("model_type", model_type or MODEL_TYPE)
    model = get_model(n_features, model_type).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])

    print(f"Loaded model from {checkpoint_path}")

    # Create datasets
    train_dataset = StockDataset(df, feature_cols, TRAIN_START, TRAIN_END)
    val_dataset = StockDataset(df, feature_cols, VAL_START, VAL_END)

    # Evaluate
    print("\n=== Training Set ===")
    train_preds, train_targets = evaluate_on_dataset(model, train_dataset)
    train_ic = compute_ic(train_preds, train_targets)
    train_rank_ic = compute_rank_ic(train_preds, train_targets)
    train_dir_acc = compute_direction_accuracy(train_preds, train_targets)

    train_daily_ic = compute_daily_ic(train_dataset, train_preds)
    train_icir_mean, train_icir = compute_icir(list(train_daily_ic.values()))

    print(f"  IC:           {train_ic:.6f}")
    print(f"  Rank IC:      {train_rank_ic:.6f}")
    print(f"  Direction Acc:{train_dir_acc:.4f}")
    print(f"  ICIR Mean IC: {train_icir_mean:.6f}")
    print(f"  ICIR:         {train_icir:.4f}")

    print("\n=== Validation Set ===")
    val_preds, val_targets = evaluate_on_dataset(model, val_dataset)
    val_ic = compute_ic(val_preds, val_targets)
    val_rank_ic = compute_rank_ic(val_preds, val_targets)
    val_dir_acc = compute_direction_accuracy(val_preds, val_targets)

    val_daily_ic = compute_daily_ic(val_dataset, val_preds)
    val_icir_mean, val_icir = compute_icir(list(val_daily_ic.values()))

    print(f"  IC:           {val_ic:.6f}")
    print(f"  Rank IC:      {val_rank_ic:.6f}")
    print(f"  Direction Acc:{val_dir_acc:.4f}")
    print(f"  ICIR Mean IC: {val_icir_mean:.6f}")
    print(f"  ICIR:         {val_icir:.4f}")

    # Return results
    results = {
        "train": {
            "ic": train_ic,
            "rank_ic": train_rank_ic,
            "direction_acc": train_dir_acc,
            "icir": train_icir,
            "icir_mean": train_icir_mean,
        },
        "val": {
            "ic": val_ic,
            "rank_ic": val_rank_ic,
            "direction_acc": val_dir_acc,
            "icir": val_icir,
            "icir_mean": val_icir_mean,
        },
        "daily_ic": {
            "train": train_daily_ic,
            "val": val_daily_ic,
        },
    }
    return results


if __name__ == "__main__":
    import sys
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else None
    model_type = sys.argv[2] if len(sys.argv) > 2 else None
    evaluate(ckpt_path, model_type)
