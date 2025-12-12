#!/usr/bin/env python3
"""
Stage 2: Hyperparameter Search

Searches over learning rate, optimizer, and loss weights using the
best augmentation preset from Stage 1.

Usage:
    python scripts/stage2_hyperparam.py [--epochs 25] [--preset moderate]
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from weed_detect.config import default_config, AugmentationConfig, Config
from weed_detect.data import load_tables
from weed_detect.tuning import grid_search, random_search

RESULTS_DIR = PROJECT_ROOT / "outputs" / "search_results"


def load_config() -> Config:
    """Load config from YAML file if it exists."""
    yaml_path = PROJECT_ROOT / "configs" / "config.yaml"
    if yaml_path.exists():
        return Config.from_yaml(yaml_path)
    return default_config


def load_stage1_result():
    """Load best preset from Stage 1 results."""
    result_file = RESULTS_DIR / "stage1_augmentation_presets.json"
    if result_file.exists():
        with open(result_file, "r") as f:
            data = json.load(f)
            # Find best trial
            best = max(data.get("trials", []), key=lambda t: t.get("map50", 0), default=None)
            if best:
                return best.get("config", {}).get("preset", "moderate")
    return "moderate"


def main():
    parser = argparse.ArgumentParser(description="Stage 2: Hyperparameter search")
    parser.add_argument("--epochs", type=int, default=50, help="Epochs per trial (default: 50)")
    parser.add_argument("--preset", type=str, default=None, help="Override augmentation preset")
    args = parser.parse_args()
    
    print("=" * 70)
    print("STAGE 2: HYPERPARAMETER SEARCH")
    print("=" * 70)
    
    cfg = load_config()
    tables = load_tables(cfg)
    
    # Get augmentation preset
    preset = args.preset or load_stage1_result()
    print(f"\nUsing augmentation preset: {preset}")
    
    aug_config = getattr(AugmentationConfig, preset, AugmentationConfig.moderate)()
    base_config = aug_config.to_train_args()
    
    # Phase 1: Learning rate sweep
    print("\n" + "=" * 60)
    print("Phase 2a: Learning Rate Sweep (4 trials)")
    print("=" * 60)
    
    lr_results = grid_search(
        tables=tables,
        param_grid={"lr0": [0.001, 0.005, 0.01, 0.02]},
        epochs_per_trial=args.epochs,
        base_config=base_config,
        cfg=cfg,
        verbose=True,
    )
    
    best_lr = lr_results.best_trial.config.get("lr0", 0.01)
    print(f"\nBest learning rate: {best_lr}")
    
    # Phase 2: Other hyperparameters
    print("\n" + "=" * 60)
    print("Phase 2b: Optimizer & Regularization Search (4 trials)")
    print("=" * 60)
    
    base_config["lr0"] = best_lr
    
    other_results = random_search(
        tables=tables,
        params=["optimizer", "weight_decay", "box", "cls", "dropout"],
        n_trials=4,
        epochs_per_trial=args.epochs,
        base_config=base_config,
        cfg=cfg,
        verbose=True,
    )
    
    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lr_results.to_json(RESULTS_DIR / "stage2_lr_sweep.json")
    other_results.to_json(RESULTS_DIR / "stage2_hyperparam_search.json")
    
    # Combine best config
    best_config = {
        "lr0": best_lr,
        **{k: other_results.best_trial.config.get(k) 
           for k in ["optimizer", "weight_decay", "box", "cls", "dropout"]
           if k in other_results.best_trial.config}
    }
    
    with open(RESULTS_DIR / "stage2_best_config.json", "w") as f:
        json.dump(best_config, f, indent=2)
    
    print(f"\n" + "=" * 70)
    print("STAGE 2 COMPLETE")
    print("=" * 70)
    print(f"\nBest configuration:")
    for k, v in best_config.items():
        print(f"  {k}: {v}")
    print(f"\nResults saved to: {RESULTS_DIR}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

