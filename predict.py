#!/usr/bin/env python3
"""
predict.py - Top-Level Prediction Script

Generate predictions and Kaggle submission CSV.

Usage:
    python predict.py                        # Auto-find latest weights
    python predict.py --weights path/to/best.pt
    python predict.py --optimize-threshold   # Optimize on validation first
    python predict.py --conf 0.3             # Custom confidence threshold
"""

import sys
from pathlib import Path

# Add src to path for direct execution
src_path = Path(__file__).parent / "src"
if src_path.exists() and str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from weed_detect.config import Config
from weed_detect.inference import (
    create_submission_csv,
    predict_with_optimized_threshold,
    find_best_weights,
    validate_submission,
)


def main():
    """Main prediction entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate predictions and submission")
    parser.add_argument("--config", type=str, help="YAML config file")
    parser.add_argument("--weights", type=str, help="Model weights path")
    parser.add_argument("--conf", type=float, default=0.25, 
                        help="Confidence threshold (default: 0.25)")
    parser.add_argument("--output", type=str, default="submission.csv",
                        help="Output CSV file")
    parser.add_argument("--optimize-threshold", action="store_true",
                        help="Optimize confidence threshold on validation set")
    parser.add_argument("--device", type=int, default=0)
    
    args = parser.parse_args()
    
    # Build configuration
    if args.config and Path(args.config).exists():
        cfg = Config.from_yaml(args.config)
    else:
        cfg = Config()
    
    cfg.inference.confidence_threshold = args.conf
    cfg.inference.device = args.device
    
    # Find weights if not specified
    weights_path = args.weights
    if not weights_path:
        weights_path = find_best_weights(cfg)
        if not weights_path:
            print("Error: No model weights found.")
            print("  Train a model first or specify --weights path/to/best.pt")
            return 1
        print(f"Using latest weights: {weights_path}")
    
    # Generate submission
    if args.optimize_threshold:
        print("\nOptimizing confidence threshold on validation set...")
        submission_path, best_thresh = predict_with_optimized_threshold(
            cfg=cfg,
            weights_path=weights_path,
            output_path=args.output,
        )
        print(f"\n  Optimal threshold: {best_thresh:.2f}")
    else:
        submission_path = create_submission_csv(
            cfg=cfg,
            weights_path=weights_path,
            confidence=args.conf,
            output_path=args.output,
        )
    
    # Validate submission
    print("\nValidating submission...")
    validation = validate_submission(submission_path, cfg)
    
    if validation["valid"]:
        print("  ✓ Submission is valid")
    else:
        print("  ✗ Validation errors:")
        for err in validation["errors"]:
            print(f"    - {err}")
    
    if validation.get("warnings"):
        for warn in validation["warnings"]:
            print(f"  ⚠ {warn}")
    
    print("\n" + "=" * 70)
    print("✓ SUBMISSION READY")
    print("=" * 70)
    print(f"\n  File: {submission_path}")
    print("\n  Next: Upload to Kaggle!")
    print("=" * 70)


if __name__ == "__main__":
    main()