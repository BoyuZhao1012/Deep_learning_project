"""Main entry point for stock prediction pipeline.

Usage:
    python main.py prepare       # Build processed data and features cache
    python main.py train         # Train the model (GRU+Attention by default)
    python main.py train --model transformer  # Train with Transformer
    python main.py evaluate      # Evaluate on train/val sets
    python main.py backtest      # Run historical backtest
    python main.py predict       # Generate predictions for latest date
    python main.py all           # Run full pipeline: prepare → train → evaluate → backtest
    python main.py update        # Update data incrementally and retrain
"""

import sys
import argparse
import os


def cmd_prepare():
    """Build processed data and features cache."""
    print("=" * 60)
    print("STEP 1: Building processed data cache")
    print("=" * 60)
    from data_loader import build_processed_data
    build_processed_data(force_rebuild=True)

    print("\n" + "=" * 60)
    print("STEP 2: Computing features")
    print("=" * 60)
    from features import build_features
    build_features(force_rebuild=True)

    print("\nCache built successfully. Ready for training.")


def cmd_train(model_type="gru_attention", resume=False):
    """Train the model."""
    print(f"\n{'='*60}")
    print(f"TRAINING: {model_type}")
    print("=" * 60)
    from train import train
    model, history = train(model_type=model_type,
                           resume_from=resume if resume else None)
    return model


def cmd_evaluate(model_type=None, checkpoint=None):
    """Evaluate model on train/val sets."""
    from evaluate import evaluate
    return evaluate(checkpoint_path=checkpoint, model_type=model_type)


def cmd_backtest(model_type=None, checkpoint=None):
    """Run historical backtest."""
    from backtest import run_backtest
    return run_backtest(checkpoint_path=checkpoint, model_type=model_type)


def cmd_predict(target_date=None):
    """Generate trading signals."""
    from predict import main as predict_main
    import sys
    # Simulate arg parsing
    argv = ["predict.py"]
    if target_date:
        argv.append(str(target_date))
    sys.argv = argv
    predict_main()


def cmd_update():
    """Update data incrementally and retrain."""
    print("Updating data...")
    from data_loader import update_daily_data
    df = update_daily_data()

    print("Rebuilding features...")
    from features import build_features
    build_features(force_rebuild=True)

    print("Retraining model...")
    cmd_train(model_type=MODEL_TYPE)


def main():
    parser = argparse.ArgumentParser(description="Stock Prediction Pipeline")
    parser.add_argument("command", nargs="?", default="all",
                        choices=["prepare", "train", "evaluate", "backtest",
                                 "predict", "update", "all"],
                        help="Which step to run")
    parser.add_argument("--model", "-m", default="gru_attention",
                        choices=["gru_attention", "transformer"],
                        help="Model architecture (default: gru_attention)")
    parser.add_argument("--checkpoint", "-c", default=None,
                        help="Checkpoint path for eval/backtest")
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from checkpoint")
    parser.add_argument("--date", "-d", default=None,
                        help="Target date for predictions (YYYYMMDD)")

    args = parser.parse_args()

    if args.command == "prepare":
        cmd_prepare()

    elif args.command == "train":
        cmd_train(model_type=args.model, resume=args.resume)

    elif args.command == "evaluate":
        cmd_evaluate(model_type=args.model, checkpoint=args.checkpoint)

    elif args.command == "backtest":
        cmd_backtest(model_type=args.model, checkpoint=args.checkpoint)

    elif args.command == "predict":
        cmd_predict(target_date=args.date)

    elif args.command == "update":
        cmd_update()

    elif args.command == "all":
        cmd_prepare()
        cmd_train(model_type=args.model)
        cmd_evaluate(model_type=args.model)
        cmd_backtest(model_type=args.model)

    print("\nDone.")


if __name__ == "__main__":
    main()
