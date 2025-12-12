"""
main.py - Command Line Interface

Orchestrates all weed detection workflows from command line.

Usage:
    python -m weed_detect.main check         # Check environment
    python -m weed_detect.main analyze       # Analyze dataset
    python -m weed_detect.main train         # Train model
    python -m weed_detect.main predict       # Generate predictions
    python -m weed_detect.main search        # Hyperparameter search
    python -m weed_detect.main tables list   # List 3LC table versions
    python -m weed_detect.main tables stats  # Show 3LC table statistics
    python -m weed_detect.main tables diff   # Compare local vs 3LC tables
    python -m weed_detect.main tables export # Export 3LC tables to local files
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

from .config import Config, AugmentationConfig, TrainingConfig


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Cotton Weed Detection Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Check environment
    python -m weed_detect.main check
    
    # Analyze dataset for training recommendations
    python -m weed_detect.main analyze
    python -m weed_detect.main analyze --validate  # Also validate labels
    
    # Train with defaults
    python -m weed_detect.main train
    
    # Train with custom settings
    python -m weed_detect.main train --run-name v2_experiment --epochs 100 --augmentation aggressive
    
    # Generate predictions with per-class threshold optimization
    python -m weed_detect.main predict --weights runs/best.pt --per-class
    
    # Run hyperparameter search
    python -m weed_detect.main search --type random --params lr0 optimizer --trials 10
        """,
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # === check command ===
    check_parser = subparsers.add_parser("check", help="Check environment and dataset")
    
    # === analyze command ===
    analyze_parser = subparsers.add_parser("analyze", help="Analyze dataset and get recommendations")
    analyze_parser.add_argument("--validate", action="store_true", 
                                help="Also validate labels for errors")
    analyze_parser.add_argument("--split", type=str, default="train",
                                choices=["train", "val", "both"],
                                help="Which split to analyze")
    analyze_parser.add_argument("--verbose", "-v", action="store_true",
                                help="Show detailed per-image and per-class statistics")
    
    # === train command ===
    train_parser = subparsers.add_parser("train", help="Train model")
    train_parser.add_argument("--config", type=str, help="YAML config file path")
    train_parser.add_argument("--run-name", type=str, default="yolov8n_baseline")
    train_parser.add_argument("--description", type=str, default="Training run")
    train_parser.add_argument("--epochs", type=int, default=50)
    train_parser.add_argument("--batch-size", type=int, default=16)
    train_parser.add_argument("--lr", type=float, default=0.01)
    train_parser.add_argument("--optimizer", type=str, default="AdamW")
    train_parser.add_argument("--device", type=int, default=0)
    train_parser.add_argument("--augmentation", type=str, default="moderate",
                              choices=["minimal", "light", "moderate", "aggressive", 
                                       "small_objects", "class_imbalance", "lighting_robust",
                                       "fine_tune", "none"])
    train_parser.add_argument("--train-table-url", type=str, help="3LC train table URL")
    train_parser.add_argument("--val-table-url", type=str, help="3LC val table URL")
    train_parser.add_argument("--register", action="store_true", help="Register tables first")
    
    # === predict command ===
    predict_parser = subparsers.add_parser("predict", help="Generate predictions")
    predict_parser.add_argument("--weights", type=str, help="Model weights path")
    predict_parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    predict_parser.add_argument("--output", type=str, default="submission.csv")
    predict_parser.add_argument("--optimize-threshold", action="store_true",
                                help="Optimize confidence threshold on validation set")
    predict_parser.add_argument("--per-class", action="store_true",
                                help="Use per-class threshold optimization (finer control)")
    predict_parser.add_argument("--optimize-for", type=str, default="f1",
                                choices=["f1", "precision", "recall"],
                                help="Metric to optimize for")
    predict_parser.add_argument("--device", type=int, default=0)
    
    # === search command ===
    search_parser = subparsers.add_parser("search", help="Hyperparameter search")
    search_parser.add_argument("--type", type=str, default="random",
                               choices=["random", "grid", "augmentation"])
    search_parser.add_argument("--params", type=str, nargs="+",
                               default=["lr0", "optimizer", "weight_decay"],
                               help="Parameters to search (for random search)")
    search_parser.add_argument("--grid", type=str, help="Suggested grid name (for grid search)")
    search_parser.add_argument("--trials", type=int, default=10, help="Number of trials")
    search_parser.add_argument("--epochs", type=int, default=20, help="Epochs per trial")
    search_parser.add_argument("--device", type=int, default=0)
    
    # === runs command ===
    runs_parser = subparsers.add_parser("runs", help="List and compare training runs")
    runs_parser.add_argument("--compare", type=str, nargs="+", help="Run names to compare")
    
    # === tables command ===
    tables_parser = subparsers.add_parser(
        "tables", 
        help="Manage and sync 3LC tables",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Actions:
    list    - List available table versions in 3LC
    stats   - Show statistics from 3LC tables (not local files)
    diff    - Compare local files vs 3LC tables
    export  - Export 3LC tables to local YOLO format

Examples:
    # List all table versions
    python -m weed_detect.main tables list
    
    # Show stats from 3LC tables
    python -m weed_detect.main tables stats
    
    # Compare local files vs 3LC tables
    python -m weed_detect.main tables diff
    
    # Export 3LC tables to local files (overwrites local labels)
    python -m weed_detect.main tables export
    
    # Export specific table URLs
    python -m weed_detect.main tables export --train-url "path/to/train/table" --val-url "path/to/val/table"
        """
    )
    tables_parser.add_argument("action", type=str, 
                               choices=["list", "stats", "diff", "export"],
                               help="Action to perform")
    tables_parser.add_argument("--train-url", type=str, 
                               help="Specific train table URL (for stats/export)")
    tables_parser.add_argument("--val-url", type=str,
                               help="Specific val table URL (for stats/export)")
    tables_parser.add_argument("--no-backup", action="store_true",
                               help="Don't backup existing labels before export")
    tables_parser.add_argument("--output-dir", type=str,
                               help="Output directory for export (defaults to data dir)")
    
    return parser.parse_args()


def build_config(args) -> Config:
    """Build Config from command line arguments."""
    if hasattr(args, "config") and args.config:
        cfg = Config.from_yaml(args.config)
    else:
        cfg = Config()
    
    # Apply training overrides
    if hasattr(args, "run_name"):
        cfg.training.run_name = args.run_name
    if hasattr(args, "description"):
        cfg.training.run_description = args.description
    if hasattr(args, "epochs"):
        cfg.training.epochs = args.epochs
    if hasattr(args, "batch_size"):
        cfg.training.batch_size = args.batch_size
    if hasattr(args, "lr"):
        cfg.training.lr0 = args.lr
    if hasattr(args, "optimizer"):
        cfg.training.optimizer = args.optimizer
    if hasattr(args, "device"):
        cfg.training.device = args.device
        cfg.inference.device = args.device
    
    # Apply table URLs
    if hasattr(args, "train_table_url") and args.train_table_url:
        cfg.tlc.train_table_url = args.train_table_url
    if hasattr(args, "val_table_url") and args.val_table_url:
        cfg.tlc.val_table_url = args.val_table_url
    
    # Apply augmentation preset (extended with new presets)
    if hasattr(args, "augmentation"):
        if args.augmentation == "none":
            cfg.augmentation.enabled = False
        elif args.augmentation == "minimal":
            cfg.augmentation = AugmentationConfig.minimal()
        elif args.augmentation == "light":
            cfg.augmentation = AugmentationConfig.light()
        elif args.augmentation == "moderate":
            cfg.augmentation = AugmentationConfig.moderate()
        elif args.augmentation == "aggressive":
            cfg.augmentation = AugmentationConfig.aggressive()
        elif args.augmentation == "small_objects":
            cfg.augmentation = AugmentationConfig.small_objects()
        elif args.augmentation == "class_imbalance":
            cfg.augmentation = AugmentationConfig.class_imbalance()
        elif args.augmentation == "lighting_robust":
            cfg.augmentation = AugmentationConfig.lighting_robust()
        elif args.augmentation == "fine_tune":
            cfg.augmentation = AugmentationConfig.fine_tune()
    
    # Inference overrides
    if hasattr(args, "conf"):
        cfg.inference.confidence_threshold = args.conf
    
    return cfg


def cmd_analyze(args) -> int:
    """Analyze command: comprehensive dataset analysis with recommendations."""
    from .data import (
        analyze_dataset, print_analysis_report,
        validate_labels, print_validation_report
    )
    
    cfg = Config()
    
    print("\n" + "=" * 70)
    print("DATASET ANALYSIS")
    print("=" * 70)
    
    # Determine which splits to analyze
    if args.split == "both":
        splits = ["train", "val"]
    else:
        splits = [args.split]
    
    # Run analysis
    stats = analyze_dataset(cfg, splits=splits)
    print_analysis_report(stats, cfg, verbose=args.verbose)
    
    # Optionally validate labels
    if args.validate:
        print("\n")
        for split in splits:
            issues = validate_labels(cfg, split=split)
            print(f"\nValidating {split} labels:")
            print_validation_report(issues)
    
    return 0


def cmd_check(args) -> int:
    """Check command: verify environment and dataset."""
    from .utils import check_environment, ensure_directories
    from .data import validate_dataset, print_dataset_stats
    
    cfg = Config()
    
    print("\n" + "=" * 70)
    print("WEED DETECTION - ENVIRONMENT CHECK")
    print("=" * 70 + "\n")
    
    # Environment
    check_environment()
    
    # Directories
    print("\nEnsuring directories exist...")
    ensure_directories(cfg)
    print("  âœ“ Directories ready")
    
    # Dataset
    print("\n")
    try:
        print_dataset_stats(cfg)
        print("\nâœ“ All checks passed!")
        return 0
    except FileNotFoundError as e:
        print(f"\nâœ— Dataset error: {e}")
        return 1


def cmd_train(args) -> int:
    """Train command: train the model."""
    from .training import train
    from .data import register_tables, load_tables
    
    cfg = build_config(args)
    
    # Register tables if requested
    if args.register:
        register_tables(cfg)
    
    # Load tables
    tables = load_tables(cfg)
    
    # Train
    result = train(cfg, tables=tables)
    
    print(f"\nâœ“ Training complete: {result.run_name}")
    print(f"  mAP@0.5: {result.map50:.4f}")
    print(f"  Weights: {result.weights_path}")
    
    return 0


def cmd_predict(args) -> int:
    """Predict command: generate predictions and submission."""
    from .inference import (
        create_submission_csv, 
        full_inference_pipeline,
    )
    
    cfg = build_config(args)
    
    if args.optimize_threshold or args.per_class:
        # Use the full inference pipeline with threshold optimization
        submission_path, metadata = full_inference_pipeline(
            cfg=cfg,
            weights_path=args.weights,
            optimize_thresholds=True,
            per_class=args.per_class,
            optimize_for=args.optimize_for,
            output_path=args.output,
        )
        
        print(f"\n✓ Submission saved: {submission_path}")
        
        if args.per_class and "class_thresholds" in metadata:
            print(f"\n  Per-class thresholds (optimized for {args.optimize_for}):")
            class_names = ["Carpetweed", "Morning Glory", "Palmer Amaranth"]
            for cls, thresh in metadata["class_thresholds"].items():
                cls_name = class_names[cls] if cls < len(class_names) else f"Class {cls}"
                print(f"    {cls_name}: {thresh:.2f}")
        elif "global_threshold" in metadata:
            print(f"  Confidence threshold: {metadata['global_threshold']:.2f}")
    else:
        # Direct prediction with specified or default threshold
        submission_path = create_submission_csv(
            cfg=cfg,
            weights_path=args.weights,
            confidence=args.conf,
            output_path=args.output,
        )
        print(f"\n✓ Submission saved: {submission_path}")
    
    return 0


def cmd_search(args) -> int:
    """Search command: hyperparameter/augmentation search."""
    from .tuning import (
        random_search, grid_search, search_augmentation,
        get_suggested_grid, list_search_spaces,
    )
    from .data import load_tables
    
    cfg = build_config(args)
    cfg.training.device = args.device
    
    # Load tables
    tables = load_tables(cfg)
    
    if args.type == "random":
        result = random_search(
            tables=tables,
            params=args.params,
            n_trials=args.trials,
            epochs_per_trial=args.epochs,
            cfg=cfg,
        )
    elif args.type == "grid":
        if args.grid:
            param_grid = get_suggested_grid(args.grid)
        else:
            # Default grid from params
            param_grid = {p: [0.005, 0.01, 0.02] if p == "lr0" else ["SGD", "AdamW"]
                          for p in args.params[:2]}
        
        result = grid_search(
            tables=tables,
            param_grid=param_grid,
            epochs_per_trial=args.epochs,
            cfg=cfg,
        )
    elif args.type == "augmentation":
        result = search_augmentation(
            tables=tables,
            n_trials=args.trials,
            epochs_per_trial=args.epochs,
            cfg=cfg,
        )
    
    # Save results
    output_file = f"search_results_{args.type}.json"
    result.to_json(output_file)
    print(f"\nâœ“ Results saved: {output_file}")
    
    if result.best_trial:
        print(f"  Best mAP@0.5: {result.best_map50:.4f}")
    
    return 0


def cmd_runs(args) -> int:
    """Runs command: list and compare training runs."""
    from .utils import print_training_runs, print_run_comparison
    
    cfg = Config()
    
    if args.compare:
        print_run_comparison(args.compare, cfg)
    else:
        print_training_runs(cfg)
    
    return 0


def cmd_tables(args) -> int:
    """Tables command: manage and sync 3LC tables."""
    from .data import (
        list_table_versions, print_table_stats, print_comparison_report, export_tables
    )
    
    cfg = Config()
    
    if args.action == "list":
        print("\n" + "=" * 70)
        print("3LC TABLE DISCOVERY")
        print("=" * 70)
        
        result = list_table_versions(cfg)
        
        print(f"\nConfig Settings:")
        print(f"  Project:  {result['project_name']}")
        print(f"  Dataset:  {result['dataset_name']}")
        print(f"  Expected: {result['expected_tables']['train']}, {result['expected_tables']['val']}")
        
        if result["tables"]:
            print(f"\nDiscovered Tables ({len(result['tables'])}):")
            for t in result["tables"]:
                dataset_info = f" (dataset: {t['dataset']})" if "dataset" in t else ""
                print(f"\n  {t['name']}{dataset_info}")
                print(f"    Split: {t['split']}")
                print(f"    Rows:  {t['rows']}")
                print(f"    URL:   {t['url']}")
        else:
            print("\nNo tables found.")
        
        if result["errors"]:
            print(f"\nErrors ({len(result['errors'])}):")
            for err in result["errors"]:
                if "table_name" in err:
                    print(f"  {err['table_name']}: {err['error']}")
                else:
                    print(f"  {err}")
        
        print("\n" + "-" * 70)
        print("Tip: Use --train-url and --val-url to specify exact table URLs")
        print("=" * 70)
        return 0
    
    elif args.action == "stats":
        print("\n")
        print_table_stats(cfg, train_url=args.train_url, val_url=args.val_url)
        return 0
    
    elif args.action == "diff":
        print("\n")
        comparison = print_comparison_report(cfg)
        return 0 if not comparison.get("has_differences", True) else 0
    
    elif args.action == "export":
        print("\n")
        
        # Parse output directory
        output_dir = Path(args.output_dir) if args.output_dir else None
        
        exported = export_tables(
            cfg=cfg,
            output_dir=output_dir,
            train_url=args.train_url,
            val_url=args.val_url,
            backup=not args.no_backup,
        )
        
        # Check if export was successful
        success = all(v is not None for v in exported.values())
        return 0 if success else 1
    
    return 1


def main():
    """Main entry point."""
    args = parse_args()
    
    if args.command is None:
        print("No command specified. Use --help for usage information.")
        return 1
    
    commands = {
        "check": cmd_check,
        "analyze": cmd_analyze,
        "train": cmd_train,
        "predict": cmd_predict,
        "search": cmd_search,
        "runs": cmd_runs,
        "tables": cmd_tables,
    }
    
    handler = commands.get(args.command)
    if handler:
        return handler(args)
    else:
        print(f"Unknown command: {args.command}")
        return 1


if __name__ == "__main__":
    sys.exit(main())