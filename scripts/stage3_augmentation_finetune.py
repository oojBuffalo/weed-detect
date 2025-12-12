#!/usr/bin/env python3
"""
Stage 3: Augmentation Fine-tuning

Fine-tunes augmentation parameters using the best hyperparameters
from Stage 2.

Usage:
    python scripts/stage3_augmentation_finetune.py [--epochs 25] [--trials 8]
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from weed_detect.config import default_config, Config
from weed_detect.data import load_tables
from weed_detect.tuning import search_augmentation

RESULTS_DIR = PROJECT_ROOT / "outputs" / "search_results"


def load_config() -> Config:
    """Load config from YAML file if it exists."""
    yaml_path = PROJECT_ROOT / "configs" / "config.yaml"
    if yaml_path.exists():
        return Config.from_yaml(yaml_path)
    return default_config


def load_stage2_config():
    """Load best hyperparameters from Stage 2."""
    config_file = RESULTS_DIR / "stage2_best_config.json"
    if config_file.exists():
        with open(config_file, "r") as f:
            return json.load(f)
    return {}


def main():
    parser = argparse.ArgumentParser(description="Stage 3: Augmentation fine-tuning")
    parser.add_argument("--epochs", type=int, default=50, help="Epochs per trial (default: 50)")
    parser.add_argument("--trials", type=int, default=4, help="Number of trials (default: 4)")
    args = parser.parse_args()
    
    print("=" * 70)
    print("STAGE 3: AUGMENTATION FINE-TUNING")
    print("=" * 70)
    
    cfg = load_config()
    
    # Apply best hyperparameters from Stage 2
    stage2_config = load_stage2_config()
    if stage2_config:
        print("\nUsing hyperparameters from Stage 2:")
        for k, v in stage2_config.items():
            print(f"  {k}: {v}")
        
        if "lr0" in stage2_config:
            cfg.training.lr0 = stage2_config["lr0"]
        if "optimizer" in stage2_config:
            cfg.training.optimizer = stage2_config["optimizer"]
        if "weight_decay" in stage2_config:
            cfg.training.weight_decay = stage2_config["weight_decay"]
        if "box" in stage2_config:
            cfg.training.box = stage2_config["box"]
        if "cls" in stage2_config:
            cfg.training.cls = stage2_config["cls"]
    else:
        print("\nNo Stage 2 results found, using defaults")
    
    tables = load_tables(cfg)
    
    results = search_augmentation(
        tables=tables,
        n_trials=args.trials,
        epochs_per_trial=args.epochs,
        cfg=cfg,
        verbose=True,
    )
    
    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_json(RESULTS_DIR / "stage3_augmentation_search.json")
    
    # Save best augmentation config
    best_aug = {
        k: results.best_trial.config.get(k)
        for k in ["mosaic", "mixup", "copy_paste", "scale", "degrees", "hsv_s", "hsv_v"]
        if k in results.best_trial.config
    }
    
    with open(RESULTS_DIR / "stage3_best_augmentation.json", "w") as f:
        json.dump(best_aug, f, indent=2)
    
    print(f"\n" + "=" * 70)
    print("STAGE 3 COMPLETE")
    print("=" * 70)
    print(f"\nBest augmentation config (mAP@0.5: {results.best_map50:.4f}):")
    for k, v in best_aug.items():
        print(f"  {k}: {v}")
    print(f"\nResults saved to: {RESULTS_DIR}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

