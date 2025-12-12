#!/usr/bin/env python3
"""
Stage 4: Train Diverse Ensemble Models

Trains 3 models with intentional diversity for pseudo-ensembling:
- Model A: Best tuned configuration
- Model B: Higher LR + aggressive augmentation
- Model C: Lower LR + moderate augmentation

Usage:
    python scripts/stage4_train_ensemble.py [--epochs 50]
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from weed_detect.config import Config, default_config, AugmentationConfig
from weed_detect.data import load_tables
from weed_detect.training import train

RESULTS_DIR = PROJECT_ROOT / "outputs" / "search_results"


def load_config() -> Config:
    """Load config from YAML file if it exists."""
    yaml_path = PROJECT_ROOT / "configs" / "config.yaml"
    if yaml_path.exists():
        return Config.from_yaml(yaml_path)
    return default_config
ENSEMBLE_CONFIGS_DIR = PROJECT_ROOT / "configs" / "ensemble_configs"


def load_previous_results():
    """Load best configurations from previous stages."""
    # Stage 2: Hyperparameters
    hyperparam_file = RESULTS_DIR / "stage2_best_config.json"
    hyperparams = {}
    if hyperparam_file.exists():
        with open(hyperparam_file, "r") as f:
            hyperparams = json.load(f)
    
    # Stage 3: Augmentation
    aug_file = RESULTS_DIR / "stage3_best_augmentation.json"
    augmentation = {}
    if aug_file.exists():
        with open(aug_file, "r") as f:
            augmentation = json.load(f)
    
    return hyperparams, augmentation


def main():
    parser = argparse.ArgumentParser(description="Stage 4: Train ensemble models")
    parser.add_argument("--epochs", type=int, default=50, help="Epochs per model (default: 50)")
    args = parser.parse_args()
    
    print("=" * 70)
    print("STAGE 4: TRAINING DIVERSE ENSEMBLE MODELS")
    print("=" * 70)
    
    cfg = load_config()
    tables = load_tables(cfg)
    
    # Load previous results
    hyperparams, augmentation = load_previous_results()
    best_lr = hyperparams.get("lr0", 0.01)
    
    if hyperparams:
        print("\nUsing hyperparameters from Stage 2:")
        for k, v in hyperparams.items():
            print(f"  {k}: {v}")
    
    if augmentation:
        print("\nUsing augmentation from Stage 3:")
        for k, v in augmentation.items():
            print(f"  {k}: {v}")
    
    model_paths = []
    model_results = []
    
    # =========================================================================
    # Model A: Best tuned configuration
    # =========================================================================
    print(f"\n{'='*70}")
    print("Training Model A: Best configuration (seed 42)")
    print("="*70)
    
    cfg_a = Config()
    cfg_a.training.run_name = "ensemble_model_a"
    cfg_a.training.run_description = "Ensemble model A - Best tuned config"
    cfg_a.training.epochs = args.epochs
    cfg_a.training.lr0 = best_lr
    
    # Apply hyperparameters
    if "optimizer" in hyperparams:
        cfg_a.training.optimizer = hyperparams["optimizer"]
    if "weight_decay" in hyperparams:
        cfg_a.training.weight_decay = hyperparams["weight_decay"]
    if "box" in hyperparams:
        cfg_a.training.box = hyperparams["box"]
    if "cls" in hyperparams:
        cfg_a.training.cls = hyperparams["cls"]
    
    # Apply augmentation
    if augmentation:
        for key, value in augmentation.items():
            if hasattr(cfg_a.augmentation, key):
                setattr(cfg_a.augmentation, key, value)
    
    result_a = train(cfg_a, tables=tables)
    model_paths.append(result_a.weights_path)
    model_results.append({
        "name": "model_a",
        "config": "best_tuned",
        "map50": result_a.map50,
        "weights_path": result_a.weights_path,
    })
    
    # =========================================================================
    # Model B: Higher LR + aggressive augmentation
    # =========================================================================
    print(f"\n{'='*70}")
    print("Training Model B: Higher LR + aggressive augmentation (seed 123)")
    print("="*70)
    
    cfg_b = Config()
    cfg_b.training.run_name = "ensemble_model_b"
    cfg_b.training.run_description = "Ensemble model B - Higher LR + aggressive aug"
    cfg_b.training.epochs = args.epochs
    cfg_b.training.lr0 = best_lr * 1.1
    
    if "optimizer" in hyperparams:
        cfg_b.training.optimizer = hyperparams["optimizer"]
    
    cfg_b.augmentation = AugmentationConfig.aggressive()
    
    result_b = train(cfg_b, tables=tables)
    model_paths.append(result_b.weights_path)
    model_results.append({
        "name": "model_b",
        "config": "higher_lr_aggressive",
        "map50": result_b.map50,
        "weights_path": result_b.weights_path,
    })
    
    # =========================================================================
    # Model C: Lower LR + moderate augmentation
    # =========================================================================
    print(f"\n{'='*70}")
    print("Training Model C: Lower LR + moderate augmentation (seed 456)")
    print("="*70)
    
    cfg_c = Config()
    cfg_c.training.run_name = "ensemble_model_c"
    cfg_c.training.run_description = "Ensemble model C - Lower LR + moderate aug"
    cfg_c.training.epochs = args.epochs
    cfg_c.training.lr0 = best_lr * 0.9
    
    if "optimizer" in hyperparams:
        cfg_c.training.optimizer = hyperparams["optimizer"]
    
    cfg_c.augmentation = AugmentationConfig.moderate()
    
    result_c = train(cfg_c, tables=tables)
    model_paths.append(result_c.weights_path)
    model_results.append({
        "name": "model_c",
        "config": "lower_lr_moderate",
        "map50": result_c.map50,
        "weights_path": result_c.weights_path,
    })
    
    # =========================================================================
    # Save Results
    # =========================================================================
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ENSEMBLE_CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    
    stage_data = {
        "model_paths": model_paths,
        "model_results": model_results,
        "best_individual_map50": max(r["map50"] for r in model_results),
    }
    
    with open(RESULTS_DIR / "stage4_ensemble_models.json", "w") as f:
        json.dump(stage_data, f, indent=2, default=str)
    
    # Save ensemble config for Stage 6
    ensemble_config = {
        "model_paths": model_paths,
        "model_weights": [1.0, 1.0, 1.0],
        "wbf_iou_threshold": 0.55,
    }
    with open(ENSEMBLE_CONFIGS_DIR / "ensemble_config.json", "w") as f:
        json.dump(ensemble_config, f, indent=2)
    
    print(f"\n" + "=" * 70)
    print("STAGE 4 COMPLETE")
    print("=" * 70)
    print(f"\nTrained 3 ensemble models:")
    for r in model_results:
        print(f"  {r['name']}: mAP@0.5 = {r['map50']:.4f}")
    print(f"\nEnsemble config saved to: {ENSEMBLE_CONFIGS_DIR / 'ensemble_config.json'}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

