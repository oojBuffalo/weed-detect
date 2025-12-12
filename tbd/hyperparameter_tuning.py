"""
Hyperparameter Tuning for Cotton Weed Detection
================================================

This module provides systematic hyperparameter search capabilities for YOLOv8n
training within the competition constraints (fixed model, fixed input size).

Key Components:
1. HyperparameterConfig: Defines search spaces and defaults
2. Search strategies: Grid, Random, and Bayesian optimization
3. Integration with 3LC for experiment tracking

Usage:
    from hyperparameter_tuning import (
        get_hyperparameter_config,
        run_random_search,
        run_grid_search,
        HyperparameterConfig
    )
    
    # Quick random search
    best_config = run_random_search(
        tables=tables,
        n_trials=10,
        epochs_per_trial=20,
        project_name="cotton_weed_detection"
    )
"""

import random
import json
import itertools
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union, Callable
from dataclasses import dataclass, field, asdict
from datetime import datetime
import math


@dataclass
class HyperparameterConfig:
    """
    Complete hyperparameter configuration for YOLOv8 training.
    
    Groups hyperparameters by category for clarity.
    """
    
    # === Optimization ===
    optimizer: str = 'AdamW'        # Options: 'SGD', 'Adam', 'AdamW', 'NAdam', 'RAdam'
    lr0: float = 0.01               # Initial learning rate
    lrf: float = 0.01               # Final learning rate (lr0 * lrf)
    momentum: float = 0.937         # SGD momentum / Adam beta1
    weight_decay: float = 0.0005    # Weight decay (L2 regularization)
    
    # === Training Schedule ===
    epochs: int = 100               # Total training epochs
    patience: int = 50              # Early stopping patience (0 to disable)
    batch: int = 16                 # Batch size
    warmup_epochs: float = 3.0      # Warmup epochs
    warmup_momentum: float = 0.8    # Warmup initial momentum
    warmup_bias_lr: float = 0.1     # Warmup initial bias learning rate
    
    # === Loss Weights ===
    box: float = 7.5                # Box loss weight
    cls: float = 0.5                # Classification loss weight
    dfl: float = 1.5                # Distribution focal loss weight
    
    # === Detection Thresholds ===
    conf: float = 0.001             # Confidence threshold for validation
    iou: float = 0.7                # IoU threshold for NMS
    
    # === Regularization ===
    dropout: float = 0.0            # Dropout rate (0.0 to disable)
    label_smoothing: float = 0.0    # Label smoothing epsilon
    
    # === Hardware ===
    device: Union[int, str] = 0     # GPU device or 'cpu'
    workers: int = 8                # DataLoader workers
    
    # === Fixed by Competition ===
    imgsz: int = 640                # Image size (FIXED)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for model.train()"""
        return asdict(self)
    
    def to_json(self) -> str:
        """Serialize to JSON string"""
        return json.dumps(asdict(self), indent=2)
    
    @classmethod
    def from_json(cls, json_str: str) -> 'HyperparameterConfig':
        """Deserialize from JSON string"""
        return cls(**json.loads(json_str))


# =============================================================================
# SEARCH SPACES
# =============================================================================

# Define search ranges for each hyperparameter
SEARCH_SPACES: Dict[str, Dict[str, Any]] = {
    
    # Learning rate: Log-uniform sampling is most appropriate
    'lr0': {
        'type': 'log_uniform',
        'low': 1e-4,
        'high': 1e-1,
        'default': 0.01,
    },
    
    # Final LR ratio
    'lrf': {
        'type': 'log_uniform',
        'low': 0.001,
        'high': 0.1,
        'default': 0.01,
    },
    
    # Optimizer choice
    'optimizer': {
        'type': 'categorical',
        'choices': ['SGD', 'Adam', 'AdamW'],
        'default': 'AdamW',
    },
    
    # Momentum (for SGD) / beta1 (for Adam)
    'momentum': {
        'type': 'uniform',
        'low': 0.85,
        'high': 0.99,
        'default': 0.937,
    },
    
    # Weight decay
    'weight_decay': {
        'type': 'log_uniform',
        'low': 1e-5,
        'high': 1e-2,
        'default': 0.0005,
    },
    
    # Batch size: Powers of 2
    'batch': {
        'type': 'categorical',
        'choices': [8, 16, 32],
        'default': 16,
    },
    
    # Warmup epochs
    'warmup_epochs': {
        'type': 'uniform',
        'low': 1.0,
        'high': 10.0,
        'default': 3.0,
    },
    
    # Box loss weight
    'box': {
        'type': 'uniform',
        'low': 5.0,
        'high': 10.0,
        'default': 7.5,
    },
    
    # Classification loss weight
    'cls': {
        'type': 'uniform',
        'low': 0.2,
        'high': 1.0,
        'default': 0.5,
    },
    
    # Label smoothing
    'label_smoothing': {
        'type': 'uniform',
        'low': 0.0,
        'high': 0.1,
        'default': 0.0,
    },
    
    # IoU threshold for NMS
    'iou': {
        'type': 'uniform',
        'low': 0.5,
        'high': 0.8,
        'default': 0.7,
    },
    
    # Dropout
    'dropout': {
        'type': 'uniform',
        'low': 0.0,
        'high': 0.3,
        'default': 0.0,
    },
}


def sample_hyperparameter(name: str, space: Optional[Dict] = None) -> Any:
    """
    Sample a single hyperparameter from its search space.
    
    Args:
        name: Hyperparameter name
        space: Optional custom search space dict
        
    Returns:
        Sampled value
    """
    if space is None:
        if name not in SEARCH_SPACES:
            raise ValueError(f"Unknown hyperparameter: {name}")
        space = SEARCH_SPACES[name]
    
    if space['type'] == 'uniform':
        return random.uniform(space['low'], space['high'])
    
    elif space['type'] == 'log_uniform':
        log_low = math.log(space['low'])
        log_high = math.log(space['high'])
        return math.exp(random.uniform(log_low, log_high))
    
    elif space['type'] == 'int_uniform':
        return random.randint(space['low'], space['high'])
    
    elif space['type'] == 'categorical':
        return random.choice(space['choices'])
    
    else:
        raise ValueError(f"Unknown sampling type: {space['type']}")


def sample_config(
    params_to_search: List[str],
    base_config: Optional[HyperparameterConfig] = None
) -> HyperparameterConfig:
    """
    Sample a complete configuration with specified parameters randomized.
    
    Args:
        params_to_search: List of parameter names to randomize
        base_config: Base configuration (defaults used for non-searched params)
        
    Returns:
        HyperparameterConfig with sampled values
    """
    if base_config is None:
        base_config = HyperparameterConfig()
    
    config_dict = base_config.to_dict()
    
    for param in params_to_search:
        if param in SEARCH_SPACES:
            config_dict[param] = sample_hyperparameter(param)
    
    return HyperparameterConfig(**config_dict)


# =============================================================================
# PRESET CONFIGURATIONS
# =============================================================================

HYPERPARAMETER_PRESETS: Dict[str, HyperparameterConfig] = {
    
    # Conservative baseline
    'baseline': HyperparameterConfig(
        optimizer='AdamW',
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        epochs=100,
        patience=50,
        batch=16,
        warmup_epochs=3.0,
        box=7.5,
        cls=0.5,
    ),
    
    # Faster convergence with higher LR
    'fast_converge': HyperparameterConfig(
        optimizer='AdamW',
        lr0=0.02,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.001,
        epochs=50,
        patience=20,
        batch=16,
        warmup_epochs=5.0,
        box=7.5,
        cls=0.5,
    ),
    
    # SGD with momentum (often better generalization)
    'sgd_classic': HyperparameterConfig(
        optimizer='SGD',
        lr0=0.01,
        lrf=0.001,
        momentum=0.95,
        weight_decay=0.0005,
        epochs=150,
        patience=50,
        batch=16,
        warmup_epochs=5.0,
        box=7.5,
        cls=0.5,
    ),
    
    # Small batch for limited GPU memory
    'low_memory': HyperparameterConfig(
        optimizer='AdamW',
        lr0=0.005,  # Lower LR for smaller batches
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        epochs=100,
        patience=50,
        batch=8,
        warmup_epochs=3.0,
        box=7.5,
        cls=0.5,
    ),
    
    # Heavy regularization for small datasets
    'regularized': HyperparameterConfig(
        optimizer='AdamW',
        lr0=0.01,
        lrf=0.001,
        momentum=0.937,
        weight_decay=0.01,  # Higher weight decay
        epochs=100,
        patience=30,
        batch=16,
        warmup_epochs=5.0,
        box=7.5,
        cls=0.5,
        dropout=0.1,
        label_smoothing=0.05,
    ),
    
    # Emphasize classification accuracy
    'classification_focus': HyperparameterConfig(
        optimizer='AdamW',
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        epochs=100,
        patience=50,
        batch=16,
        warmup_epochs=3.0,
        box=5.0,   # Lower box weight
        cls=1.0,   # Higher classification weight
    ),
    
    # Emphasize localization accuracy
    'localization_focus': HyperparameterConfig(
        optimizer='AdamW',
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        epochs=100,
        patience=50,
        batch=16,
        warmup_epochs=3.0,
        box=10.0,  # Higher box weight
        cls=0.3,   # Lower classification weight
    ),
}


def get_hyperparameter_config(preset: str = 'baseline', **overrides) -> Dict[str, Any]:
    """
    Get a hyperparameter preset with optional overrides.
    
    Args:
        preset: Preset name
        **overrides: Values to override
        
    Returns:
        Dictionary for model.train()
    """
    if preset not in HYPERPARAMETER_PRESETS:
        available = ', '.join(HYPERPARAMETER_PRESETS.keys())
        raise ValueError(f"Unknown preset '{preset}'. Available: {available}")
    
    config = HYPERPARAMETER_PRESETS[preset].to_dict()
    config.update(overrides)
    return config


# =============================================================================
# SEARCH STRATEGIES
# =============================================================================

class SearchResult:
    """Container for hyperparameter search results."""
    
    def __init__(self):
        self.trials: List[Dict[str, Any]] = []
        self.best_config: Optional[Dict[str, Any]] = None
        self.best_metric: float = 0.0
        self.best_trial_idx: int = -1
        
    def add_trial(self, config: Dict[str, Any], metric: float, run_name: str):
        """Record a trial result."""
        trial = {
            'config': config.copy(),
            'metric': metric,
            'run_name': run_name,
            'timestamp': datetime.now().isoformat(),
        }
        self.trials.append(trial)
        
        if metric > self.best_metric:
            self.best_metric = metric
            self.best_config = config.copy()
            self.best_trial_idx = len(self.trials) - 1
    
    def summary(self) -> str:
        """Generate a summary of the search."""
        lines = [
            "=" * 70,
            "HYPERPARAMETER SEARCH RESULTS",
            "=" * 70,
            f"Total trials: {len(self.trials)}",
            f"Best metric (mAP@0.5): {self.best_metric:.4f}",
            f"Best trial: #{self.best_trial_idx + 1}",
            "",
            "Best configuration:",
        ]
        
        if self.best_config:
            for k, v in sorted(self.best_config.items()):
                lines.append(f"  {k}: {v}")
        
        lines.append("=" * 70)
        return "\n".join(lines)
    
    def to_json(self, filepath: str):
        """Save results to JSON file."""
        with open(filepath, 'w') as f:
            json.dump({
                'trials': self.trials,
                'best_config': self.best_config,
                'best_metric': self.best_metric,
                'best_trial_idx': self.best_trial_idx,
            }, f, indent=2)


def run_random_search(
    tables: Dict,
    n_trials: int = 10,
    epochs_per_trial: int = 20,
    params_to_search: Optional[List[str]] = None,
    project_name: str = "cotton_weed_detection",
    base_augmentation: Optional[Dict] = None,
    device: int = 0,
    verbose: bool = True,
) -> SearchResult:
    """
    Run random hyperparameter search.
    
    Args:
        tables: Dict with 'train' and 'val' 3LC tables
        n_trials: Number of random configurations to try
        epochs_per_trial: Training epochs per trial
        params_to_search: Which params to search (default: lr0, optimizer, weight_decay, batch)
        project_name: 3LC project name
        base_augmentation: Augmentation config to use
        device: GPU device
        verbose: Print progress
        
    Returns:
        SearchResult with all trials and best configuration
    """
    # Lazy imports to avoid errors if packages not installed
    from tlc_ultralytics import YOLO, Settings
    
    if params_to_search is None:
        params_to_search = ['lr0', 'optimizer', 'weight_decay', 'batch']
    
    results = SearchResult()
    
    for trial in range(n_trials):
        # Sample configuration
        config = sample_config(params_to_search)
        config_dict = config.to_dict()
        config_dict['epochs'] = epochs_per_trial
        config_dict['device'] = device
        
        # Add augmentation if provided
        if base_augmentation:
            config_dict.update(base_augmentation)
        
        run_name = f"hp_search_trial_{trial+1:02d}"
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"Trial {trial+1}/{n_trials}: {run_name}")
            print(f"{'='*70}")
            for param in params_to_search:
                print(f"  {param}: {config_dict.get(param)}")
        
        # Setup 3LC tracking
        settings = Settings(
            project_name=project_name,
            run_name=run_name,
            run_description=f"Random search trial {trial+1}",
        )
        
        # Train
        model = YOLO("yolov8n.pt")
        train_results = model.train(
            tables=tables,
            name=run_name,
            settings=settings,
            val=True,
            **config_dict
        )
        
        # Extract best mAP@0.5
        metric = train_results.results_dict.get('metrics/mAP50(B)', 0.0)
        results.add_trial(config_dict, metric, run_name)
        
        if verbose:
            print(f"  mAP@0.5: {metric:.4f}")
            print(f"  Best so far: {results.best_metric:.4f}")
    
    if verbose:
        print(results.summary())
    
    return results


def create_grid(param_grids: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    """
    Create all combinations of parameter values for grid search.
    
    Args:
        param_grids: Dict mapping param names to lists of values
        
    Returns:
        List of configuration dicts
    """
    keys = list(param_grids.keys())
    values = list(param_grids.values())
    
    configs = []
    for combo in itertools.product(*values):
        config = dict(zip(keys, combo))
        configs.append(config)
    
    return configs


def run_grid_search(
    tables: Dict,
    param_grids: Dict[str, List[Any]],
    epochs_per_trial: int = 20,
    project_name: str = "cotton_weed_detection",
    base_config: Optional[Dict] = None,
    base_augmentation: Optional[Dict] = None,
    device: int = 0,
    verbose: bool = True,
) -> SearchResult:
    """
    Run grid hyperparameter search.
    
    Args:
        tables: Dict with 'train' and 'val' 3LC tables
        param_grids: Dict mapping param names to lists of values to try
        epochs_per_trial: Training epochs per trial
        project_name: 3LC project name
        base_config: Base hyperparameter config
        base_augmentation: Augmentation config
        device: GPU device
        verbose: Print progress
        
    Returns:
        SearchResult with all trials
        
    Example:
        param_grids = {
            'lr0': [0.001, 0.01, 0.1],
            'optimizer': ['SGD', 'AdamW'],
            'batch': [8, 16],
        }
        results = run_grid_search(tables, param_grids, epochs_per_trial=30)
    """
    from tlc_ultralytics import YOLO, Settings
    
    configs = create_grid(param_grids)
    n_trials = len(configs)
    
    if verbose:
        print(f"Grid search: {n_trials} configurations")
    
    results = SearchResult()
    
    if base_config is None:
        base_config = HyperparameterConfig().to_dict()
    
    for trial, grid_config in enumerate(configs):
        # Merge base config with grid values
        config_dict = base_config.copy()
        config_dict.update(grid_config)
        config_dict['epochs'] = epochs_per_trial
        config_dict['device'] = device
        
        if base_augmentation:
            config_dict.update(base_augmentation)
        
        # Create descriptive run name
        param_str = "_".join(f"{k}={v}" for k, v in grid_config.items())
        run_name = f"grid_{trial+1:02d}_{param_str[:50]}"
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"Trial {trial+1}/{n_trials}")
            for k, v in grid_config.items():
                print(f"  {k}: {v}")
        
        settings = Settings(
            project_name=project_name,
            run_name=run_name,
            run_description=f"Grid search: {grid_config}",
        )
        
        model = YOLO("yolov8n.pt")
        train_results = model.train(
            tables=tables,
            name=run_name,
            settings=settings,
            val=True,
            **config_dict
        )
        
        metric = train_results.results_dict.get('metrics/mAP50(B)', 0.0)
        results.add_trial(config_dict, metric, run_name)
        
        if verbose:
            print(f"  mAP@0.5: {metric:.4f}")
    
    if verbose:
        print(results.summary())
    
    return results


# =============================================================================
# SUGGESTED SEARCH CONFIGURATIONS
# =============================================================================

SUGGESTED_SEARCHES = {
    
    # Quick validation of learning rate (most impactful hyperparameter)
    'lr_sweep': {
        'lr0': [0.001, 0.005, 0.01, 0.02, 0.05],
    },
    
    # Optimizer comparison
    'optimizer_comparison': {
        'optimizer': ['SGD', 'Adam', 'AdamW'],
        'lr0': [0.01],
    },
    
    # Batch size impact (affects gradient noise and convergence)
    'batch_sweep': {
        'batch': [8, 16, 32],
        'lr0': [0.01],  # May need to scale LR with batch size
    },
    
    # Loss weight tuning for detection vs classification
    'loss_weights': {
        'box': [5.0, 7.5, 10.0],
        'cls': [0.3, 0.5, 1.0],
    },
    
    # Regularization exploration
    'regularization': {
        'weight_decay': [0.0001, 0.0005, 0.001, 0.005],
        'dropout': [0.0, 0.1, 0.2],
    },
    
    # Comprehensive search (use with short epochs_per_trial)
    'comprehensive': {
        'lr0': [0.005, 0.01, 0.02],
        'optimizer': ['SGD', 'AdamW'],
        'weight_decay': [0.0005, 0.001],
    },
}


def get_suggested_search(name: str) -> Dict[str, List[Any]]:
    """Get a predefined search grid configuration."""
    if name not in SUGGESTED_SEARCHES:
        available = ', '.join(SUGGESTED_SEARCHES.keys())
        raise ValueError(f"Unknown search '{name}'. Available: {available}")
    return SUGGESTED_SEARCHES[name].copy()


def list_suggested_searches() -> None:
    """Print available suggested search configurations."""
    print("=" * 70)
    print("SUGGESTED HYPERPARAMETER SEARCHES")
    print("=" * 70)
    
    for name, grid in SUGGESTED_SEARCHES.items():
        n_combos = 1
        for values in grid.values():
            n_combos *= len(values)
        
        params = ', '.join(f"{k}({len(v)})" for k, v in grid.items())
        print(f"\n  {name}:")
        print(f"    Parameters: {params}")
        print(f"    Total combinations: {n_combos}")
    
    print("\n" + "=" * 70)


if __name__ == '__main__':
    # Demo
    print("Hyperparameter Tuning Module")
    print("=" * 70)
    
    print("\nAvailable presets:")
    for name in HYPERPARAMETER_PRESETS:
        print(f"  - {name}")
    
    print("\n")
    list_suggested_searches()