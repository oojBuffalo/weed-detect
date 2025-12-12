"""
Training Utility for Cotton Weed Detection
===========================================

A unified interface for training YOLOv8n with augmentation presets,
hyperparameter configurations, and 3LC experiment tracking.

This module simplifies the train-fix-retrain loop by:
1. Combining augmentation and hyperparameter configs
2. Providing simple entry points for common workflows
3. Logging all experiments for reproducibility

Usage:
    from training_utils import train_model, quick_experiment
    
    # Simple training with presets
    results = train_model(
        tables=tables,
        augmentation_preset='moderate',
        hyperparameter_preset='baseline',
        run_name='v1_baseline',
        epochs=50
    )
    
    # Quick experiment for testing changes
    results = quick_experiment(
        tables=tables,
        description="Testing higher LR",
        lr0=0.02
    )
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional, List, Union
from datetime import datetime
from dataclasses import dataclass

# Import our configuration modules
from augmentation_configs import (
    get_augmentation_config,
    PRESETS as AUG_PRESETS,
    AugmentationConfig,
)
from hyperparameter_tuning import (
    get_hyperparameter_config,
    HYPERPARAMETER_PRESETS as HP_PRESETS,
    HyperparameterConfig,
)


@dataclass
class TrainingResult:
    """Container for training results with metadata."""
    
    run_name: str
    mAP50: float
    mAP50_95: float
    precision: float
    recall: float
    epochs_trained: int
    config: Dict[str, Any]
    weights_path: str
    timestamp: str
    
    def summary(self) -> str:
        """Generate a summary string."""
        return (
            f"Run: {self.run_name}\n"
            f"  mAP@0.5:    {self.mAP50:.4f}\n"
            f"  mAP@0.5:95: {self.mAP50_95:.4f}\n"
            f"  Precision:  {self.precision:.4f}\n"
            f"  Recall:     {self.recall:.4f}\n"
            f"  Epochs:     {self.epochs_trained}\n"
            f"  Weights:    {self.weights_path}"
        )
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'run_name': self.run_name,
            'mAP50': self.mAP50,
            'mAP50_95': self.mAP50_95,
            'precision': self.precision,
            'recall': self.recall,
            'epochs_trained': self.epochs_trained,
            'config': self.config,
            'weights_path': self.weights_path,
            'timestamp': self.timestamp,
        }


class ExperimentLogger:
    """
    Logs all training experiments for reproducibility.
    
    Creates a JSON file tracking all runs with their configurations and results.
    """
    
    def __init__(self, log_file: str = "experiments.json"):
        self.log_file = Path(log_file)
        self.experiments: List[Dict] = []
        self._load()
    
    def _load(self):
        """Load existing experiments from file."""
        if self.log_file.exists():
            with open(self.log_file, 'r') as f:
                self.experiments = json.load(f)
    
    def _save(self):
        """Save experiments to file."""
        with open(self.log_file, 'w') as f:
            json.dump(self.experiments, f, indent=2)
    
    def log(self, result: TrainingResult):
        """Log a training result."""
        self.experiments.append(result.to_dict())
        self._save()
    
    def get_best(self, metric: str = 'mAP50') -> Optional[Dict]:
        """Get the best experiment by metric."""
        if not self.experiments:
            return None
        return max(self.experiments, key=lambda x: x.get(metric, 0))
    
    def summary(self, n: int = 5) -> str:
        """Get summary of top N experiments."""
        sorted_exps = sorted(
            self.experiments, 
            key=lambda x: x.get('mAP50', 0),
            reverse=True
        )
        
        lines = ["=" * 70, "TOP EXPERIMENTS", "=" * 70]
        for i, exp in enumerate(sorted_exps[:n]):
            lines.append(
                f"{i+1}. {exp['run_name']:30s} | mAP@0.5: {exp['mAP50']:.4f}"
            )
        lines.append("=" * 70)
        return "\n".join(lines)


# Global experiment logger
_logger = ExperimentLogger()


def train_model(
    tables: Dict,
    run_name: str,
    augmentation_preset: str = 'moderate',
    hyperparameter_preset: str = 'baseline',
    project_name: str = 'cotton_weed_detection',
    run_description: str = '',
    epochs: Optional[int] = None,
    device: int = 0,
    workers: int = 8,
    log_experiment: bool = True,
    **overrides
) -> TrainingResult:
    """
    Train YOLOv8n with preset configurations.
    
    This is the primary training interface, combining augmentation and
    hyperparameter presets into a single call.
    
    Args:
        tables: Dict with 'train' and 'val' 3LC Tables
        run_name: Name for this training run (should be descriptive)
        augmentation_preset: Name of augmentation preset
            Options: 'minimal', 'light', 'moderate', 'aggressive',
                     'small_objects', 'class_imbalance', 'lighting_robust', 'fine_tune'
        hyperparameter_preset: Name of hyperparameter preset
            Options: 'baseline', 'fast_converge', 'sgd_classic', 'low_memory',
                     'regularized', 'classification_focus', 'localization_focus'
        project_name: 3LC project name
        run_description: Description for experiment tracking
        epochs: Override epochs from preset (optional)
        device: GPU device (0 for first GPU, 'cpu' for CPU)
        workers: DataLoader workers
        log_experiment: Whether to log to experiments.json
        **overrides: Any additional parameters to override
        
    Returns:
        TrainingResult with metrics and metadata
        
    Example:
        # Train with moderate augmentation and baseline hyperparameters
        result = train_model(
            tables=tables,
            run_name='v2_after_label_fixes',
            augmentation_preset='moderate',
            hyperparameter_preset='baseline',
            epochs=50,
            run_description='Training after fixing Morning Glory mislabels'
        )
        print(result.summary())
    """
    from tlc_ultralytics import YOLO, Settings
    
    # Get preset configurations
    aug_config = get_augmentation_config(augmentation_preset)
    hp_config = get_hyperparameter_config(hyperparameter_preset)
    
    # Merge configurations (hyperparameters take precedence for shared keys)
    config = {**aug_config, **hp_config}
    
    # Apply overrides
    config.update(overrides)
    config['device'] = device
    config['workers'] = workers
    
    if epochs is not None:
        config['epochs'] = epochs
    
    # Setup 3LC tracking
    settings = Settings(
        project_name=project_name,
        run_name=run_name,
        run_description=run_description or f"Aug: {augmentation_preset}, HP: {hyperparameter_preset}",
        image_embeddings_dim=2,
    )
    
    print("=" * 70)
    print(f"TRAINING: {run_name}")
    print("=" * 70)
    print(f"Augmentation preset: {augmentation_preset}")
    print(f"Hyperparameter preset: {hyperparameter_preset}")
    print(f"Epochs: {config['epochs']}")
    print(f"Batch size: {config['batch']}")
    print(f"Learning rate: {config['lr0']}")
    print(f"Optimizer: {config['optimizer']}")
    print("=" * 70)
    
    # Train model
    model = YOLO("yolov8n.pt")
    results = model.train(
        tables=tables,
        name=run_name,
        settings=settings,
        val=True,
        **config
    )
    
    # Extract metrics
    metrics = results.results_dict
    weights_path = str(Path(f"runs/detect/{run_name}/weights/best.pt"))
    
    training_result = TrainingResult(
        run_name=run_name,
        mAP50=metrics.get('metrics/mAP50(B)', 0.0),
        mAP50_95=metrics.get('metrics/mAP50-95(B)', 0.0),
        precision=metrics.get('metrics/precision(B)', 0.0),
        recall=metrics.get('metrics/recall(B)', 0.0),
        epochs_trained=config['epochs'],
        config=config,
        weights_path=weights_path,
        timestamp=datetime.now().isoformat(),
    )
    
    if log_experiment:
        _logger.log(training_result)
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(training_result.summary())
    
    return training_result


def quick_experiment(
    tables: Dict,
    description: str,
    project_name: str = 'cotton_weed_detection',
    epochs: int = 20,
    device: int = 0,
    **config_overrides
) -> TrainingResult:
    """
    Run a quick experiment with custom configuration.
    
    Use this for rapid testing of specific hyperparameter changes.
    Automatically generates a timestamped run name.
    
    Args:
        tables: Dict with 'train' and 'val' tables
        description: Short description of what you're testing
        project_name: 3LC project name
        epochs: Number of epochs (default 20 for quick experiments)
        device: GPU device
        **config_overrides: Any parameters to override
        
    Returns:
        TrainingResult
        
    Example:
        # Test higher learning rate
        result = quick_experiment(
            tables=tables,
            description="Higher LR test",
            lr0=0.05,
            epochs=15
        )
        
        # Test aggressive augmentation
        result = quick_experiment(
            tables=tables,
            description="More augmentation",
            mosaic=1.0,
            mixup=0.2,
            copy_paste=0.2
        )
    """
    # Generate timestamped run name
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"exp_{timestamp}"
    
    return train_model(
        tables=tables,
        run_name=run_name,
        augmentation_preset='moderate',
        hyperparameter_preset='baseline',
        project_name=project_name,
        run_description=description,
        epochs=epochs,
        device=device,
        **config_overrides
    )


def compare_augmentations(
    tables: Dict,
    presets: List[str] = None,
    epochs_per_preset: int = 30,
    project_name: str = 'cotton_weed_detection',
    device: int = 0,
) -> Dict[str, TrainingResult]:
    """
    Compare multiple augmentation presets.
    
    Trains the same model with different augmentation strategies to identify
    which works best for your data.
    
    Args:
        tables: Dict with 'train' and 'val' tables
        presets: List of augmentation preset names (default: all)
        epochs_per_preset: Epochs for each preset
        project_name: 3LC project name
        device: GPU device
        
    Returns:
        Dict mapping preset names to TrainingResults
    """
    if presets is None:
        presets = ['minimal', 'light', 'moderate', 'aggressive']
    
    results = {}
    
    for preset in presets:
        print(f"\n{'='*70}")
        print(f"TESTING AUGMENTATION PRESET: {preset}")
        print(f"{'='*70}")
        
        result = train_model(
            tables=tables,
            run_name=f"aug_compare_{preset}",
            augmentation_preset=preset,
            hyperparameter_preset='baseline',
            project_name=project_name,
            epochs=epochs_per_preset,
            device=device,
        )
        results[preset] = result
    
    # Print comparison
    print("\n" + "=" * 70)
    print("AUGMENTATION COMPARISON RESULTS")
    print("=" * 70)
    print(f"{'Preset':<20} {'mAP@0.5':<10} {'mAP@0.5:95':<12} {'Precision':<10} {'Recall':<10}")
    print("-" * 70)
    
    for preset, result in sorted(results.items(), key=lambda x: x[1].mAP50, reverse=True):
        print(f"{preset:<20} {result.mAP50:<10.4f} {result.mAP50_95:<12.4f} "
              f"{result.precision:<10.4f} {result.recall:<10.4f}")
    
    print("=" * 70)
    
    return results


def compare_hyperparameters(
    tables: Dict,
    presets: List[str] = None,
    epochs_per_preset: int = 30,
    project_name: str = 'cotton_weed_detection',
    device: int = 0,
) -> Dict[str, TrainingResult]:
    """
    Compare multiple hyperparameter presets.
    
    Args:
        tables: Dict with 'train' and 'val' tables
        presets: List of hyperparameter preset names
        epochs_per_preset: Epochs for each preset
        project_name: 3LC project name
        device: GPU device
        
    Returns:
        Dict mapping preset names to TrainingResults
    """
    if presets is None:
        presets = ['baseline', 'fast_converge', 'sgd_classic', 'regularized']
    
    results = {}
    
    for preset in presets:
        print(f"\n{'='*70}")
        print(f"TESTING HYPERPARAMETER PRESET: {preset}")
        print(f"{'='*70}")
        
        result = train_model(
            tables=tables,
            run_name=f"hp_compare_{preset}",
            augmentation_preset='moderate',
            hyperparameter_preset=preset,
            project_name=project_name,
            epochs=epochs_per_preset,
            device=device,
        )
        results[preset] = result
    
    # Print comparison
    print("\n" + "=" * 70)
    print("HYPERPARAMETER COMPARISON RESULTS")
    print("=" * 70)
    print(f"{'Preset':<20} {'mAP@0.5':<10} {'mAP@0.5:95':<12} {'Precision':<10} {'Recall':<10}")
    print("-" * 70)
    
    for preset, result in sorted(results.items(), key=lambda x: x[1].mAP50, reverse=True):
        print(f"{preset:<20} {result.mAP50:<10.4f} {result.mAP50_95:<12.4f} "
              f"{result.precision:<10.4f} {result.recall:<10.4f}")
    
    print("=" * 70)
    
    return results


def print_all_options():
    """Print all available presets and options."""
    print("=" * 70)
    print("AVAILABLE AUGMENTATION PRESETS")
    print("=" * 70)
    for name in AUG_PRESETS:
        print(f"  - {name}")
    
    print("\n" + "=" * 70)
    print("AVAILABLE HYPERPARAMETER PRESETS")
    print("=" * 70)
    for name in HP_PRESETS:
        print(f"  - {name}")
    
    print("\n" + "=" * 70)
    print("EXPERIMENT HISTORY")
    print("=" * 70)
    print(_logger.summary())


# =============================================================================
# CONVENIENCE FUNCTIONS FOR SPECIFIC SCENARIOS
# =============================================================================

def train_for_small_objects(
    tables: Dict,
    run_name: str = 'small_object_optimized',
    epochs: int = 50,
    **kwargs
) -> TrainingResult:
    """
    Training configuration optimized for small object detection.
    
    Carpetweed in particular can be quite small and blend with soil.
    This configuration emphasizes scale augmentation and mosaic.
    """
    return train_model(
        tables=tables,
        run_name=run_name,
        augmentation_preset='small_objects',
        hyperparameter_preset='baseline',
        epochs=epochs,
        # Additional small object optimizations
        scale=0.9,
        mosaic=1.0,
        copy_paste=0.2,
        close_mosaic=5,
        **kwargs
    )


def train_for_class_balance(
    tables: Dict,
    run_name: str = 'class_balanced',
    epochs: int = 50,
    **kwargs
) -> TrainingResult:
    """
    Training configuration for imbalanced class distributions.
    
    Uses heavy copy-paste augmentation to balance class frequencies.
    """
    return train_model(
        tables=tables,
        run_name=run_name,
        augmentation_preset='class_imbalance',
        hyperparameter_preset='regularized',
        epochs=epochs,
        copy_paste=0.3,
        label_smoothing=0.05,
        **kwargs
    )


def train_after_label_fixes(
    tables: Dict,
    run_name: str = 'post_label_fix',
    epochs: int = 50,
    description: str = 'Training after fixing labels in 3LC Dashboard',
    **kwargs
) -> TrainingResult:
    """
    Configuration for retraining after fixing labels in 3LC Dashboard.
    
    Uses milder augmentation to let the model learn from corrected labels.
    """
    return train_model(
        tables=tables,
        run_name=run_name,
        augmentation_preset='fine_tune',
        hyperparameter_preset='baseline',
        epochs=epochs,
        run_description=description,
        **kwargs
    )


if __name__ == '__main__':
    print_all_options()