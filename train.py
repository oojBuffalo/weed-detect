#!/usr/bin/env python3
"""
train.py - Top-Level Training Script

Simple entry point for training. Edit configuration below or use CLI arguments.

Usage:
    python train.py                          # Use defaults
    python train.py --run-name v2_exp        # Custom run name
    python train.py --epochs 100 --augmentation aggressive
    python train.py --register               # Register tables first
"""

import sys
from pathlib import Path

# Add src to path for direct execution
src_path = Path(__file__).parent / "src"
if src_path.exists() and str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from weed_detect.config import Config, AugmentationConfig, TrainingConfig
from weed_detect.data import register_tables, load_tables
from weed_detect.training import train
from weed_detect.utils import check_environment


def main():
    """Main training entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Train YOLOv8n for weed detection")
    parser.add_argument("--config", type=str, help="YAML config file")
    parser.add_argument("--run-name", type=str, default="yolov8n_baseline")
    parser.add_argument("--description", type=str, default="Training run")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--optimizer", type=str, default="AdamW", 
                        choices=["SGD", "Adam", "AdamW"])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--augmentation", type=str, default="moderate",
                        choices=["none", "minimal", "moderate", "aggressive"])
    parser.add_argument("--train-table-url", type=str, help="3LC train table URL")
    parser.add_argument("--val-table-url", type=str, help="3LC val table URL")
    parser.add_argument("--register", action="store_true", 
                        help="Register tables with 3LC first")
    
    args = parser.parse_args()
    
    # Build configuration
    if args.config and Path(args.config).exists():
        cfg = Config.from_yaml(args.config)
    else:
        cfg = Config()
    
    # Apply CLI overrides
    cfg.training.run_name = args.run_name
    cfg.training.run_description = args.description
    cfg.training.epochs = args.epochs
    cfg.training.batch_size = args.batch_size
    cfg.training.lr0 = args.lr
    cfg.training.optimizer = args.optimizer
    cfg.training.device = args.device
    
    # Table URLs
    if args.train_table_url:
        cfg.tlc.train_table_url = args.train_table_url
    if args.val_table_url:
        cfg.tlc.val_table_url = args.val_table_url
    
    # Augmentation preset
    if args.augmentation == "none":
        cfg.augmentation.enabled = False
    elif args.augmentation == "minimal":
        cfg.augmentation = AugmentationConfig.minimal()
    elif args.augmentation == "moderate":
        cfg.augmentation = AugmentationConfig.moderate()
    elif args.augmentation == "aggressive":
        cfg.augmentation = AugmentationConfig.aggressive()
    
    # Check environment
    check_environment()
    
    # Register tables if requested
    if args.register:
        register_tables(cfg)
    
    # Load tables
    tables = load_tables(cfg)
    
    # Train
    result = train(cfg, tables=tables)
    
    print("\n" + "=" * 70)
    print("✓ TRAINING COMPLETE")
    print("=" * 70)
    print(f"\n  Run:     {result.run_name}")
    print(f"  mAP@0.5: {result.map50:.4f}")
    print(f"  Weights: {result.weights_path}")
    print("\n  Next steps:")
    print("    1. Analyze in Dashboard: https://dashboard.3lc.ai")
    print("    2. Generate submission: python predict.py")
    print("=" * 70)


if __name__ == "__main__":
    main()