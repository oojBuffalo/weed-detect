#!/usr/bin/env python3
"""
Stage 6: Generate Ensemble Submission

Creates a pseudo-ensemble from trained models and generates
the final submission CSV using Weighted Box Fusion.

Usage:
    python scripts/stage6_ensemble.py [--conf 0.25]
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from weed_detect.config import default_config, Config
from weed_detect.ensemble import PseudoEnsemble

RESULTS_DIR = PROJECT_ROOT / "outputs" / "search_results"


def load_config() -> Config:
    """Load config from YAML file if it exists."""
    yaml_path = PROJECT_ROOT / "configs" / "config.yaml"
    if yaml_path.exists():
        return Config.from_yaml(yaml_path)
    return default_config
ENSEMBLE_CONFIGS_DIR = PROJECT_ROOT / "configs" / "ensemble_configs"


def load_ensemble_config():
    """Load ensemble configuration."""
    config_file = ENSEMBLE_CONFIGS_DIR / "ensemble_config.json"
    if config_file.exists():
        with open(config_file, "r") as f:
            return json.load(f)
    return {}


def main():
    parser = argparse.ArgumentParser(description="Stage 6: Generate ensemble submission")
    parser.add_argument("--conf", type=float, default=None, 
                       help="Confidence threshold (default: from Stage 5)")
    parser.add_argument("--wbf-conf", type=float, default=0.1,
                       help="Confidence threshold for WBF (default: 0.1)")
    args = parser.parse_args()
    
    print("=" * 70)
    print("STAGE 6: GENERATE ENSEMBLE SUBMISSION")
    print("=" * 70)
    
    cfg = load_config()
    ensemble_config = load_ensemble_config()
    
    if not ensemble_config.get("model_paths"):
        print("\n  ERROR: No ensemble configuration found!")
        print("  Please run Stages 4-5 first.")
        return 1
    
    model_paths = ensemble_config["model_paths"]
    
    # Validate model paths
    valid_paths = [p for p in model_paths if Path(p).exists()]
    if not valid_paths:
        print("\n  ERROR: No valid model files found!")
        print("  Expected paths:")
        for p in model_paths:
            print(f"    {p}")
        return 1
    
    # Get confidence threshold
    if args.conf is not None:
        conf_threshold = args.conf
    else:
        conf_threshold = ensemble_config.get("recommended_threshold", 0.25)
    
    print(f"\n  Models: {len(valid_paths)}")
    print(f"  WBF confidence: {args.wbf_conf}")
    print(f"  Final confidence threshold: {conf_threshold:.2f}")
    
    # Create ensemble
    print(f"\n  Loading models...")
    ensemble = PseudoEnsemble(
        model_paths=valid_paths,
        model_weights=ensemble_config.get("model_weights", [1.0] * len(valid_paths)),
        device=cfg.inference.device,
    )
    
    # Generate submission
    test_images = cfg.paths.abs_test_images
    output_dir = cfg.paths.abs_submissions_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_csv = output_dir / f"submission_ensemble_{timestamp}.csv"
    
    print(f"\n  Generating predictions...")
    submission_path = ensemble.predict_and_save(
        image_dir=str(test_images),
        output_csv=str(output_csv),
        conf_threshold=args.wbf_conf,
        final_conf_threshold=conf_threshold,
    )
    
    # Save stage results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    stage_data = {
        "model_paths": valid_paths,
        "confidence_threshold": conf_threshold,
        "wbf_confidence": args.wbf_conf,
        "submission_path": str(submission_path),
        "timestamp": timestamp,
    }
    
    with open(RESULTS_DIR / "stage6_submission.json", "w") as f:
        json.dump(stage_data, f, indent=2)
    
    print(f"\n" + "=" * 70)
    print("STAGE 6 COMPLETE")
    print("=" * 70)
    print(f"\n  ✓ Submission generated: {submission_path}")
    print(f"\n  Next steps:")
    print(f"    1. Review submission: head {output_csv}")
    print(f"    2. Submit to Kaggle competition")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

