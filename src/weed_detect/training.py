"""
training.py - Training Pipeline for Cotton Weed Detection

Handles:
- YOLOv8n model training with 3LC tracking
- Training result extraction and logging
- Run comparison utilities

Competition Rules:
    - YOLOv8n ONLY (enforced here)
    - 640 input size (enforced here)
    - Hyperparameter tuning allowed
"""

from pathlib import Path
from typing import Dict, Optional, Any, List
from dataclasses import dataclass, asdict
from datetime import datetime
import json

import torch
from tlc_ultralytics import YOLO, Settings
import tlc

from .config import Config, default_config, PROJECT_ROOT, AugmentationConfig, TrainingConfig
from .data import load_tables
from .utils import check_environment


@dataclass
class TrainingResult:
    """
    Container for training results with metrics and metadata.
    
    Provides structured access to training outcomes for comparison and logging.
    """
    run_name: str
    map50: float           # mAP@0.5
    map50_95: float        # mAP@0.5:0.95
    precision: float
    recall: float
    epochs_trained: int
    weights_path: str
    config: Dict[str, Any]
    timestamp: str
    
    def __repr__(self) -> str:
        return (
            f"TrainingResult(run={self.run_name}, "
            f"mAP50={self.map50:.4f}, P={self.precision:.4f}, R={self.recall:.4f})"
        )
    
    def summary(self) -> str:
        return (
            f"Run: {self.run_name}\n"
            f"  mAP@0.5:    {self.map50:.4f}\n"
            f"  mAP@0.5:95: {self.map50_95:.4f}\n"
            f"  Precision:  {self.precision:.4f}\n"
            f"  Recall:     {self.recall:.4f}\n"
            f"  Epochs:     {self.epochs_trained}\n"
            f"  Weights:    {self.weights_path}"
        )
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    def save(self, filepath: str) -> None:
        """Save result to JSON file."""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, filepath: str) -> "TrainingResult":
        """Load result from JSON file."""
        with open(filepath, 'r') as f:
            return cls(**json.load(f))


def create_settings(cfg: Config) -> Settings:
    """Create 3LC Settings object for run tracking."""
    return Settings(
        project_name=cfg.tlc.project_name,
        run_name=cfg.training.run_name,
        run_description=cfg.training.run_description,
        image_embeddings_dim=cfg.tlc.image_embeddings_dim,
    )


def get_train_args(cfg: Config) -> Dict[str, Any]:
    """
    Build training arguments from config.
    
    Returns kwargs dict for model.train().
    """
    t = cfg.training
    
    args = {
        # Core params
        "epochs": t.epochs,
        "imgsz": t.image_size,
        "batch": t.batch_size,
        "device": t.device,
        "workers": t.workers,
        
        # Optimizer
        "optimizer": t.optimizer,
        "lr0": t.lr0,
        "lrf": t.lrf,
        "momentum": t.momentum,
        "weight_decay": t.weight_decay,
        
        # Warmup
        "warmup_epochs": t.warmup_epochs,
        "warmup_momentum": t.warmup_momentum,
        "warmup_bias_lr": t.warmup_bias_lr,
        
        # Loss weights
        "box": t.box,
        "cls": t.cls,
        "dfl": t.dfl,
        
        # Regularization
        "dropout": t.dropout,
        "label_smoothing": t.label_smoothing,
        
        # Behavior
        "patience": t.patience,
        "val": t.val,
        "plots": t.plots,
        
        # Output directory
        "project": str(cfg.paths.abs_runs_dir),
    }
    
    # Add augmentation args
    aug_args = cfg.augmentation.to_train_args()
    args.update(aug_args)
    
    return args


def train(
    cfg: Config = default_config,
    tables: Optional[Dict[str, tlc.Table]] = None,
    resume: Optional[str] = None,
) -> TrainingResult:
    """
    Train YOLOv8n model with 3LC tracking.
    
    Args:
        cfg: Configuration object with all settings
        tables: Pre-loaded tables dict. If None, loads automatically.
        resume: Path to checkpoint to resume from
        
    Returns:
        TrainingResult with metrics and metadata
    """
    print("=" * 70)
    print("COTTON WEED DETECTION - TRAINING")
    print("=" * 70)
    
    check_environment()
    
    # Enforce competition constraints
    if cfg.training.image_size != 640:
        print(f"\n⚠️  image_size={cfg.training.image_size} changed to 640 (competition rule)")
        cfg.training.image_size = 640
    
    # Load tables
    if tables is None:
        tables = load_tables(cfg)
    
    # Print configuration
    print("\n" + "=" * 70)
    print("CONFIGURATION")
    print("=" * 70)
    t = cfg.training
    print(f"\n  Run Name: {t.run_name}")
    print(f"  Description: {t.run_description}")
    print(f"\n  Training:")
    print(f"    Epochs:     {t.epochs}")
    print(f"    Batch Size: {t.batch_size}")
    print(f"    Optimizer:  {t.optimizer}")
    print(f"    LR:         {t.lr0} → {t.lr0 * t.lrf}")
    print(f"    Patience:   {t.patience}")
    
    if cfg.augmentation.enabled:
        print(f"\n  Augmentation: ENABLED")
        print(f"    Mosaic:     {cfg.augmentation.mosaic}")
        print(f"    Mixup:      {cfg.augmentation.mixup}")
        print(f"    Copy-Paste: {cfg.augmentation.copy_paste}")
    else:
        print(f"\n  Augmentation: DISABLED")
    
    print(f"\n  Dataset:")
    print(f"    Training:   {len(tables['train'])} samples")
    print(f"    Validation: {len(tables['val'])} samples")
    
    # Create 3LC settings
    settings = create_settings(cfg)
    
    # Load model
    print("\n" + "=" * 70)
    print("LOADING MODEL")
    print("=" * 70)
    
    if resume:
        print(f"\n  Resuming from: {resume}")
        model = YOLO(resume)
    else:
        pretrained_path = cfg.paths.abs_pretrained_weights
        if pretrained_path.exists():
            print(f"\n  Loading from: {pretrained_path}")
            model = YOLO(str(pretrained_path))
        else:
            print(f"\n  Downloading YOLOv8n pretrained weights...")
            model = YOLO("yolov8n.pt")
    print("  ✓ Model loaded (YOLOv8n: 3M parameters)")
    
    # Build training arguments
    train_args = get_train_args(cfg)
    train_args["tables"] = tables
    train_args["name"] = t.run_name
    train_args["settings"] = settings
    
    # Train
    print("\n" + "=" * 70)
    print("TRAINING STARTED")
    print("=" * 70 + "\n")
    
    results = model.train(**train_args)
    
    # Extract metrics
    metrics = results.results_dict
    weights_path = str(cfg.paths.abs_runs_dir / t.run_name / "weights" / "best.pt")
    
    training_result = TrainingResult(
        run_name=t.run_name,
        map50=metrics.get('metrics/mAP50(B)', 0.0),
        map50_95=metrics.get('metrics/mAP50-95(B)', 0.0),
        precision=metrics.get('metrics/precision(B)', 0.0),
        recall=metrics.get('metrics/recall(B)', 0.0),
        epochs_trained=t.epochs,
        weights_path=weights_path,
        config=train_args,
        timestamp=datetime.now().isoformat(),
    )
    
    # Print results
    print("\n" + "=" * 70)
    print("✓ TRAINING COMPLETE!")
    print("=" * 70)
    print(f"\n{training_result.summary()}")
    print(f"\n  Next steps:")
    print(f"    1. Analyze in Dashboard: https://dashboard.3lc.ai")
    print(f"    2. Generate predictions: python predict.py")
    print(f"    3. Fix data issues and retrain!")
    
    return training_result


def quick_experiment(
    tables: Dict[str, tlc.Table],
    description: str,
    epochs: int = 20,
    augmentation: Optional[AugmentationConfig] = None,
    **config_overrides,
) -> TrainingResult:
    """
    Run a quick experiment with custom configuration.
    
    Automatically generates timestamped run name. Use for rapid testing.
    
    Args:
        tables: Dict with 'train' and 'val' tables
        description: Short description of what you're testing
        epochs: Number of epochs (default 20 for quick tests)
        augmentation: Augmentation config (default: moderate)
        **config_overrides: Any TrainingConfig parameters to override
        
    Returns:
        TrainingResult
        
    Example:
        result = quick_experiment(
            tables=tables,
            description="Testing higher LR",
            lr0=0.02,
            epochs=15
        )
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"exp_{timestamp}"
    
    cfg = Config()
    cfg.training = TrainingConfig.baseline(run_name=run_name)
    cfg.training.run_description = description
    cfg.training.epochs = epochs
    
    # Apply overrides
    for key, value in config_overrides.items():
        if hasattr(cfg.training, key):
            setattr(cfg.training, key, value)
    
    if augmentation is not None:
        cfg.augmentation = augmentation
    else:
        cfg.augmentation = AugmentationConfig.moderate()
    
    return train(cfg, tables=tables)


def compare_runs(run_names: List[str], cfg: Config = default_config) -> None:
    """
    Compare metrics across multiple training runs.
    
    Reads results.csv from each run directory and prints comparison table.
    
    Args:
        run_names: List of run names to compare
        cfg: Config for path resolution
    """
    from .utils import get_run_metrics
    
    print("\n" + "=" * 70)
    print("RUN COMPARISON")
    print("=" * 70)
    
    # Collect metrics
    runs_data = []
    for name in run_names:
        metrics = get_run_metrics(name, cfg)
        if metrics:
            runs_data.append((name, metrics))
        else:
            print(f"  ⚠️  Could not load metrics for: {name}")
    
    if not runs_data:
        print("  No valid runs to compare.")
        return
    
    # Print table
    print(f"\n{'Run Name':<30} {'mAP@0.5':>10} {'mAP@0.5:95':>12} {'Precision':>10} {'Recall':>10}")
    print("-" * 76)
    
    # Sort by mAP50 descending
    runs_data.sort(key=lambda x: x[1].get('map50', 0), reverse=True)
    
    for name, metrics in runs_data:
        print(f"{name:<30} "
              f"{metrics.get('map50', 0):>10.4f} "
              f"{metrics.get('map50_95', 0):>12.4f} "
              f"{metrics.get('precision', 0):>10.4f} "
              f"{metrics.get('recall', 0):>10.4f}")
    
    # Highlight best
    best_name, best_metrics = runs_data[0]
    print("-" * 76)
    print(f"Best: {best_name} (mAP@0.5: {best_metrics.get('map50', 0):.4f})")
    print("=" * 70)