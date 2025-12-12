#!/usr/bin/env python3
"""
Stage 5: Confidence Threshold Optimization

Optimizes confidence thresholds for each ensemble model:
- Global threshold optimization (per model)
- Per-class threshold optimization

Usage:
    python scripts/stage5_confidence.py
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ultralytics import YOLO
from weed_detect.config import default_config, Config
from weed_detect.inference import optimize_confidence_threshold, find_per_class_thresholds

RESULTS_DIR = PROJECT_ROOT / "outputs" / "search_results"


def load_config() -> Config:
    """Load config from YAML file if it exists."""
    yaml_path = PROJECT_ROOT / "configs" / "config.yaml"
    if yaml_path.exists():
        return Config.from_yaml(yaml_path)
    return default_config
ENSEMBLE_CONFIGS_DIR = PROJECT_ROOT / "configs" / "ensemble_configs"


def load_model_paths():
    """Load model paths from Stage 4 results."""
    # Try ensemble config first
    config_file = ENSEMBLE_CONFIGS_DIR / "ensemble_config.json"
    if config_file.exists():
        with open(config_file, "r") as f:
            data = json.load(f)
            return data.get("model_paths", [])
    
    # Fall back to stage 4 results
    results_file = RESULTS_DIR / "stage4_ensemble_models.json"
    if results_file.exists():
        with open(results_file, "r") as f:
            data = json.load(f)
            return data.get("model_paths", [])
    
    return []


def main():
    parser = argparse.ArgumentParser(description="Stage 5: Confidence threshold optimization")
    parser.add_argument("--metric", type=str, default="f1", 
                       choices=["f1", "precision", "recall"],
                       help="Metric to optimize (default: f1)")
    args = parser.parse_args()
    
    print("=" * 70)
    print("STAGE 5: CONFIDENCE THRESHOLD OPTIMIZATION")
    print("=" * 70)
    
    cfg = load_config()
    model_paths = load_model_paths()
    
    if not model_paths:
        print("\n  ERROR: No model paths found!")
        print("  Please run Stage 4 first to train ensemble models.")
        return 1
    
    print(f"\n  Found {len(model_paths)} models to optimize")
    print(f"  Optimizing for: {args.metric}")
    
    val_images = cfg.paths.abs_val_images
    val_labels = cfg.paths.abs_val_labels
    
    model_thresholds = {}
    per_class_thresholds = {}
    
    for i, path in enumerate(model_paths):
        model_name = Path(path).parent.parent.name
        print(f"\n{'='*60}")
        print(f"Model {i+1}/{len(model_paths)}: {model_name}")
        print("="*60)
        
        if not Path(path).exists():
            print(f"  WARNING: Model file not found: {path}")
            continue
        
        model = YOLO(path)
        
        # Global threshold optimization
        print("\n  Global threshold optimization:")
        best_thresh, metrics = optimize_confidence_threshold(
            model=model,
            val_images_path=val_images,
            val_labels_path=val_labels,
            optimize_for=args.metric,
            device=cfg.inference.device,
        )
        model_thresholds[path] = best_thresh
        
        # Per-class threshold optimization
        print("\n  Per-class threshold optimization:")
        class_thresh, class_metrics = find_per_class_thresholds(
            model=model,
            val_images_path=val_images,
            val_labels_path=val_labels,
            optimize_for=args.metric,
            device=cfg.inference.device,
        )
        per_class_thresholds[path] = {str(k): v for k, v in class_thresh.items()}
    
    if not model_thresholds:
        print("\n  ERROR: No models could be optimized!")
        return 1
    
    # Calculate recommended ensemble threshold
    avg_threshold = sum(model_thresholds.values()) / len(model_thresholds)
    
    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    stage_data = {
        "model_thresholds": model_thresholds,
        "per_class_thresholds": per_class_thresholds,
        "recommended_ensemble_threshold": avg_threshold,
        "optimized_for": args.metric,
    }
    
    with open(RESULTS_DIR / "stage5_thresholds.json", "w") as f:
        json.dump(stage_data, f, indent=2)
    
    # Update ensemble config with recommended threshold
    config_file = ENSEMBLE_CONFIGS_DIR / "ensemble_config.json"
    if config_file.exists():
        with open(config_file, "r") as f:
            ensemble_config = json.load(f)
        ensemble_config["recommended_threshold"] = avg_threshold
        ensemble_config["per_model_thresholds"] = model_thresholds
        with open(config_file, "w") as f:
            json.dump(ensemble_config, f, indent=2)
    
    print(f"\n" + "=" * 70)
    print("STAGE 5 COMPLETE")
    print("=" * 70)
    print(f"\nOptimal thresholds (optimized for {args.metric}):")
    for path, thresh in model_thresholds.items():
        model_name = Path(path).parent.parent.name
        print(f"  {model_name}: {thresh:.2f}")
    print(f"\nRecommended ensemble threshold: {avg_threshold:.2f}")
    print(f"\nResults saved to: {RESULTS_DIR / 'stage5_thresholds.json'}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

