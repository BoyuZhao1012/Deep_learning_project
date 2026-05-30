"""Training pipeline with validation, checkpointing, and resume support."""

import os
import json
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from config import *
from model import get_model, get_loss_fn, PearsonCorrLoss
from dataset import get_dataloaders


def compute_ic(predictions, targets):
    """Compute Pearson IC between predictions and targets."""
    pred = np.array(predictions)
    targ = np.array(targets)
    mask = ~(np.isnan(pred) | np.isnan(targ) | np.isinf(pred) | np.isinf(targ))
    if mask.sum() < 10:
        return 0.0
    return np.corrcoef(pred[mask], targ[mask])[0, 1]


def compute_rank_ic(predictions, targets):
    """Compute Spearman rank IC."""
    from scipy import stats
    pred = np.array(predictions)
    targ = np.array(targets)
    mask = ~(np.isnan(pred) | np.isnan(targ) | np.isinf(pred) | np.isinf(targ))
    if mask.sum() < 10:
        return 0.0
    return stats.spearmanr(pred[mask], targ[mask])[0]


def compute_direction_accuracy(predictions, targets):
    """Fraction of predictions where sign matches target."""
    pred = np.array(predictions)
    targ = np.array(targets)
    mask = ~(np.isnan(pred) | np.isnan(targ) | np.isinf(pred) | np.isinf(targ))
    mask = mask & (pred != 0) & (targ != 0)
    if mask.sum() < 10:
        return 0.0
    correct = (np.sign(pred[mask]) == np.sign(targ[mask])).sum()
    return correct / mask.sum()


@torch.no_grad()
def validate(model, dataloader, loss_fn, pearson_loss):
    """Run validation and return metrics."""
    model.eval()
    total_loss = 0.0
    total_pearson = 0.0
    all_preds = []
    all_targets = []

    for features, targets in dataloader:
        features = features.to(DEVICE)
        targets = targets.to(DEVICE)

        outputs = model(features)
        loss = loss_fn(outputs, targets)
        p_loss = pearson_loss(outputs, targets)

        total_loss += loss.item()
        total_pearson += p_loss.item()

        all_preds.extend(outputs.cpu().numpy().tolist())
        all_targets.extend(targets.cpu().numpy().tolist())

    n_batches = len(dataloader)
    ic = compute_ic(all_preds, all_targets)
    rank_ic = compute_rank_ic(all_preds, all_targets)
    direction_acc = compute_direction_accuracy(all_preds, all_targets)

    return {
        "loss": total_loss / n_batches,
        "pearson_loss": total_pearson / n_batches,
        "ic": ic,
        "rank_ic": rank_ic,
        "direction_acc": direction_acc,
    }


def train(model_type=MODEL_TYPE, resume_from=None):
    """Main training function."""
    from features import build_features, get_feature_columns

    # Load data
    print("Loading features...")
    df = build_features()
    feature_cols = get_feature_columns(df)
    n_features = len(feature_cols)
    print(f"Using {n_features} features")

    # Create dataloaders
    train_loader, val_loader = get_dataloaders(df, feature_cols,
                                               train_stocks=1000, val_stocks=1000)

    # Model
    model = get_model(n_features, model_type).to(DEVICE)
    loss_fn = get_loss_fn("combined").to(DEVICE)
    pearson_loss = PearsonCorrLoss()

    # Optimizer
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2, eta_min=1e-6)

    # Resume
    start_epoch = 0
    best_val_ic = -1.0
    train_history = []

    if resume_from:
        ckpt = torch.load(resume_from, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_ic = ckpt.get("best_val_ic", -1.0)
        train_history = ckpt.get("history", [])
        print(f"Resumed from {resume_from}, epoch {start_epoch}")

    # Training loop
    for epoch in range(start_epoch, EPOCHS):
        model.train()
        epoch_loss = 0.0
        epoch_pearson = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

        for features, targets in pbar:
            features = features.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(features)
            loss = loss_fn(outputs, targets)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

            epoch_loss += loss.item()
            with torch.no_grad():
                p_loss = pearson_loss(outputs, targets).item()
            epoch_pearson += p_loss

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "corr": f"{-p_loss:.4f}",
            })

        scheduler.step()

        # Validation
        val_metrics = validate(model, val_loader, loss_fn, pearson_loss)

        avg_loss = epoch_loss / len(train_loader)
        avg_pearson = epoch_pearson / len(train_loader)

        print(f"Epoch {epoch+1}: "
              f"train_loss={avg_loss:.4f} train_corr={-avg_pearson:.4f} | "
              f"val_loss={val_metrics['loss']:.4f} "
              f"val_ic={val_metrics['ic']:.4f} "
              f"val_rank_ic={val_metrics['rank_ic']:.4f} "
              f"val_dir_acc={val_metrics['direction_acc']:.4f} "
              f"lr={scheduler.get_last_lr()[0]:.2e}")

        train_history.append({
            "epoch": epoch + 1,
            "train_loss": avg_loss,
            "train_corr": -avg_pearson,
            **val_metrics,
        })

        # Save checkpoint
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_ic": best_val_ic,
            "n_features": n_features,
            "feature_cols": feature_cols,
            "model_type": model_type,
            "history": train_history,
        }

        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{model_type}_last.pt")
        torch.save(checkpoint, checkpoint_path)

        if val_metrics["ic"] > best_val_ic:
            best_val_ic = val_metrics["ic"]
            best_path = os.path.join(CHECKPOINT_DIR, f"{model_type}_best.pt")
            torch.save(checkpoint, best_path)
            print(f"  [BEST] New best model (IC={best_val_ic:.4f})")

    print(f"\nTraining complete. Best val IC: {best_val_ic:.4f}")

    # Save history
    history_path = os.path.join(CHECKPOINT_DIR, f"{model_type}_history.json")
    with open(history_path, "w") as f:
        json.dump(train_history, f, indent=2, default=float)

    return model, train_history


if __name__ == "__main__":
    import sys
    model_type = sys.argv[1] if len(sys.argv) > 1 else "gru_attention"
    train(model_type)
