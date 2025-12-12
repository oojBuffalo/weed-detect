#!/usr/bin/env python3
"""
Stage 1: Augmentation Preset Comparison

Quickly compares minimal, moderate, and aggressive augmentation presets
to determine the best baseline for your dataset.

Usage:
    python scripts/stage1_augmentation.py [--epochs 25]
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from weed_detect.config import default_config, Config
from weed_detect.data import load_tables
from weed_detect.tuning import compare_augmentation_presets

RESULTS_DIR = PROJECT_ROOT / "outputs" / "search_results"


def load_config() -> Config:
    """Load config from YAML file if it exists."""
    yaml_path = PROJECT_ROOT / "configs" / "config.yaml"
    if yaml_path.exists():
        return Config.from_yaml(yaml_path)
    return default_config


def main():
    parser = argparse.ArgumentParser(description="Stage 1: Augmentation preset comparison")
    parser.add_argument("--epochs", type=int, default=50, help="Epochs per preset (default: 50)")
    args = parser.parse_args()
    
    print("=" * 70)
    print("STAGE 1: AUGMENTATION PRESET COMPARISON")
    print("=" * 70)
    
    cfg = load_config()
    tables = load_tables(cfg)
    
    results = compare_augmentation_presets(
        tables=tables,
        epochs_per_preset=args.epochs,
        cfg=cfg,
        verbose=True,
    )
    
    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_json(RESULTS_DIR / "stage1_augmentation_presets.json")
    
    print(f"\nResults saved to: {RESULTS_DIR / 'stage1_augmentation_presets.json'}")
    print(f"\nBest preset: {results.best_trial.config.get('preset')}")
    print(f"Best mAP@0.5: {results.best_map50:.4f}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

