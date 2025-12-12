"""
weed_detect - Cotton Weed Detection Package

A data-centric AI toolkit for the 3LC Cotton Weed Detection Challenge.
Designed for the train-fix-retrain workflow with 3LC integration.

Quick Start:
    from weed_detect import Config, train, predict, load_tables
    
    cfg = Config()
    tables = load_tables(cfg)
    result = train(cfg, tables)
    predict(cfg)

Competition Rules (Enforced):
    - YOLOv8n model only
    - 640 image input size
    - No ensembles or larger models
"""

# Configuration
from .config import (
    Config,
    PathConfig,
    TLCConfig,
    AugmentationConfig,
    TrainingConfig,
    InferenceConfig,
    get_config,
    default_config,
    PROJECT_ROOT,
)

# Data handling
from .data import (
    validate_dataset,
    print_dataset_stats,
    register_tables,
    load_tables,
    get_test_images,
    # Dataset analysis
    analyze_dataset,
    parse_yolo_label,
    get_recommendations,
    print_analysis_report,
    validate_labels,
    print_validation_report,
)

# Training
from .training import (
    train,
    quick_experiment,
    compare_runs,
    TrainingResult,
)

# Inference
from .inference import (
    predict,
    create_submission_csv,
    validate_submission,
    optimize_confidence_threshold,
    predict_with_optimized_threshold,
    find_best_weights,
    # Per-class threshold optimization
    find_per_class_thresholds,
    create_submission_with_per_class_thresholds,
    full_inference_pipeline,
)

# Tuning
from .tuning import (
    random_search,
    grid_search,
    search_augmentation,
    compare_augmentation_presets,
    SearchResult,
    SEARCH_SPACES,
    SUGGESTED_GRIDS,
    get_suggested_grid,
    list_search_spaces,
)

# Utilities
from .utils import (
    check_environment,
    ensure_directories,
    get_run_metrics,
    list_training_runs,
    print_training_runs,
    find_latest_weights,
    print_run_comparison,
)

__version__ = "0.3.0"
__author__ = "Cotton Weed Detection Team"

__all__ = [
    # Config
    "Config",
    "PathConfig",
    "TLCConfig",
    "AugmentationConfig",
    "TrainingConfig",
    "InferenceConfig",
    "get_config",
    "default_config",
    "PROJECT_ROOT",
    # Data
    "validate_dataset",
    "print_dataset_stats",
    "register_tables",
    "load_tables",
    "get_test_images",
    "analyze_dataset",
    "parse_yolo_label",
    "get_recommendations",
    "print_analysis_report",
    "validate_labels",
    "print_validation_report",
    # Training
    "train",
    "quick_experiment",
    "compare_runs",
    "TrainingResult",
    # Inference
    "predict",
    "create_submission_csv",
    "validate_submission",
    "optimize_confidence_threshold",
    "predict_with_optimized_threshold",
    "find_best_weights",
    "find_per_class_thresholds",
    "create_submission_with_per_class_thresholds",
    "full_inference_pipeline",
    # Tuning
    "random_search",
    "grid_search",
    "search_augmentation",
    "compare_augmentation_presets",
    "SearchResult",
    "SEARCH_SPACES",
    "SUGGESTED_GRIDS",
    "get_suggested_grid",
    "list_search_spaces",
    # Utils
    "check_environment",
    "ensure_directories",
    "get_run_metrics",
    "list_training_runs",
    "print_training_runs",
    "find_latest_weights",
    "print_run_comparison",
]