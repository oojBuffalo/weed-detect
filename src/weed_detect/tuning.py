"""
tuning.py - Hyperparameter and Augmentation Search

Provides systematic search capabilities for finding optimal training configurations
within competition constraints (YOLOv8n fixed, 640 image size fixed).

Design Philosophy:
- Search spaces defined as simple dictionaries with sampling type info
- Few suggested searches, easy to define custom ones  
- Results tracked via SearchResult dataclass
- Full 3LC integration for experiment tracking

Supported search strategies:
- Random search: Good for initial exploration
- Grid search: Good for focused refinement of specific parameters

Usage:
    from weed_detect.tuning import random_search, grid_search, SEARCH_SPACES
    
    # Random search over learning rate and optimizer
    results = random_search(
        tables=tables,
        params=['lr0', 'optimizer'],
        n_trials=10,
        epochs_per_trial=20,
    )
    print(results.summary())
"""

import random
import math
import json
import itertools
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
from dataclasses import dataclass, field, asdict
from datetime import datetime

from tlc_ultralytics import YOLO, Settings
import tlc

from .config import Config, default_config, AugmentationConfig


# =============================================================================
# SEARCH SPACES
# =============================================================================
# Each space defines: type (sampling method), range/choices, default value

SEARCH_SPACES: Dict[str, Dict[str, Any]] = {
    # === Optimizer ===
    "lr0": {
        "type": "log_uniform",
        "low": 1e-4,
        "high": 1e-1,
        "default": 0.01,
        "description": "Initial learning rate",
    },
    "lrf": {
        "type": "log_uniform",
        "low": 0.001,
        "high": 0.1,
        "default": 0.01,
        "description": "Final LR ratio (lr0 * lrf)",
    },
    "optimizer": {
        "type": "categorical",
        "choices": ["SGD", "Adam", "AdamW"],
        "default": "AdamW",
        "description": "Optimizer type",
    },
    "momentum": {
        "type": "uniform",
        "low": 0.85,
        "high": 0.99,
        "default": 0.937,
        "description": "SGD momentum / Adam beta1",
    },
    "weight_decay": {
        "type": "log_uniform",
        "low": 1e-5,
        "high": 1e-2,
        "default": 0.0005,
        "description": "L2 regularization",
    },
    
    # === Training ===
    "batch": {
        "type": "categorical",
        "choices": [8, 16, 32],
        "default": 16,
        "description": "Batch size",
    },
    "warmup_epochs": {
        "type": "uniform",
        "low": 1.0,
        "high": 10.0,
        "default": 3.0,
        "description": "Warmup epochs",
    },
    
    # === Loss Weights ===
    "box": {
        "type": "uniform",
        "low": 5.0,
        "high": 10.0,
        "default": 7.5,
        "description": "Box loss weight",
    },
    "cls": {
        "type": "uniform",
        "low": 0.2,
        "high": 1.0,
        "default": 0.5,
        "description": "Classification loss weight",
    },
    
    # === Regularization ===
    "dropout": {
        "type": "uniform",
        "low": 0.0,
        "high": 0.3,
        "default": 0.0,
        "description": "Dropout rate",
    },
    "label_smoothing": {
        "type": "uniform",
        "low": 0.0,
        "high": 0.1,
        "default": 0.0,
        "description": "Label smoothing epsilon",
    },
    
    # === Augmentation ===
    "mosaic": {
        "type": "uniform",
        "low": 0.0,
        "high": 1.0,
        "default": 1.0,
        "description": "Mosaic probability",
    },
    "mixup": {
        "type": "uniform",
        "low": 0.0,
        "high": 0.3,
        "default": 0.0,
        "description": "Mixup probability",
    },
    "copy_paste": {
        "type": "uniform",
        "low": 0.0,
        "high": 0.3,
        "default": 0.0,
        "description": "Copy-paste probability",
    },
    "scale": {
        "type": "uniform",
        "low": 0.0,
        "high": 0.9,
        "default": 0.5,
        "description": "Scale augmentation range",
    },
    "degrees": {
        "type": "uniform",
        "low": 0.0,
        "high": 20.0,
        "default": 10.0,
        "description": "Rotation degrees (+/-)",
    },
    "hsv_s": {
        "type": "uniform",
        "low": 0.0,
        "high": 0.9,
        "default": 0.7,
        "description": "HSV saturation variation",
    },
    "hsv_v": {
        "type": "uniform",
        "low": 0.0,
        "high": 0.6,
        "default": 0.4,
        "description": "HSV value variation",
    },
}


def sample_value(space: Dict[str, Any]) -> Any:
    """Sample a single value from a search space definition."""
    stype = space["type"]
    
    if stype == "uniform":
        return random.uniform(space["low"], space["high"])
    elif stype == "log_uniform":
        log_low = math.log(space["low"])
        log_high = math.log(space["high"])
        return math.exp(random.uniform(log_low, log_high))
    elif stype == "int_uniform":
        return random.randint(space["low"], space["high"])
    elif stype == "categorical":
        return random.choice(space["choices"])
    else:
        raise ValueError(f"Unknown sampling type: {stype}")


def sample_params(param_names: List[str]) -> Dict[str, Any]:
    """
    Sample values for specified parameters.
    
    Args:
        param_names: List of parameter names to sample (must be in SEARCH_SPACES)
        
    Returns:
        Dict mapping param names to sampled values
    """
    sampled = {}
    for name in param_names:
        if name not in SEARCH_SPACES:
            raise ValueError(f"Unknown parameter: {name}. Available: {list(SEARCH_SPACES.keys())}")
        sampled[name] = sample_value(SEARCH_SPACES[name])
    return sampled


def get_defaults(param_names: Optional[List[str]] = None) -> Dict[str, Any]:
    """Get default values for parameters."""
    if param_names is None:
        param_names = list(SEARCH_SPACES.keys())
    return {name: SEARCH_SPACES[name]["default"] for name in param_names if name in SEARCH_SPACES}


# =============================================================================
# SEARCH RESULTS
# =============================================================================

@dataclass
class TrialResult:
    """Result of a single search trial."""
    trial_id: int
    run_name: str
    config: Dict[str, Any]
    map50: float
    map50_95: float
    precision: float
    recall: float
    timestamp: str


@dataclass 
class SearchResult:
    """Container for hyperparameter search results."""
    search_type: str
    params_searched: List[str]
    trials: List[TrialResult] = field(default_factory=list)
    
    @property
    def best_trial(self) -> Optional[TrialResult]:
        """Get trial with highest mAP@0.5."""
        if not self.trials:
            return None
        return max(self.trials, key=lambda t: t.map50)
    
    @property
    def best_map50(self) -> float:
        """Best mAP@0.5 achieved."""
        best = self.best_trial
        return best.map50 if best else 0.0
    
    def add_trial(
        self,
        run_name: str,
        config: Dict[str, Any],
        metrics: Dict[str, float],
    ) -> None:
        """Add a trial result."""
        trial = TrialResult(
            trial_id=len(self.trials) + 1,
            run_name=run_name,
            config=config,
            map50=metrics.get("map50", 0.0),
            map50_95=metrics.get("map50_95", 0.0),
            precision=metrics.get("precision", 0.0),
            recall=metrics.get("recall", 0.0),
            timestamp=datetime.now().isoformat(),
        )
        self.trials.append(trial)
    
    def summary(self) -> str:
        """Generate summary string."""
        lines = [
            "=" * 70,
            f"SEARCH RESULTS ({self.search_type})",
            "=" * 70,
            f"Parameters searched: {', '.join(self.params_searched)}",
            f"Total trials: {len(self.trials)}",
        ]
        
        if self.trials:
            best = self.best_trial
            lines.extend([
                f"Best mAP@0.5: {best.map50:.4f} (trial {best.trial_id})",
                "",
                "Best configuration:",
            ])
            for param in self.params_searched:
                if param in best.config:
                    lines.append(f"  {param}: {best.config[param]}")
            
            lines.extend(["", "All trials (sorted by mAP@0.5):"])
            sorted_trials = sorted(self.trials, key=lambda t: t.map50, reverse=True)
            for t in sorted_trials[:10]:  # Show top 10
                lines.append(f"  {t.trial_id:3d}. {t.run_name:30s} mAP50={t.map50:.4f}")
        
        lines.append("=" * 70)
        return "\n".join(lines)
    
    def to_json(self, filepath: Union[str, Path]) -> None:
        """Save results to JSON file."""
        data = {
            "search_type": self.search_type,
            "params_searched": self.params_searched,
            "trials": [asdict(t) for t in self.trials],
            "best_trial_id": self.best_trial.trial_id if self.best_trial else None,
            "best_map50": self.best_map50,
        }
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def from_json(cls, filepath: Union[str, Path]) -> "SearchResult":
        """Load results from JSON file."""
        with open(filepath, "r") as f:
            data = json.load(f)
        
        result = cls(
            search_type=data["search_type"],
            params_searched=data["params_searched"],
        )
        for t in data["trials"]:
            result.trials.append(TrialResult(**t))
        return result


# =============================================================================
# SEARCH STRATEGIES
# =============================================================================

def _run_trial(
    tables: Dict[str, tlc.Table],
    trial_config: Dict[str, Any],
    run_name: str,
    epochs: int,
    cfg: Config,
) -> Dict[str, float]:
    """
    Run a single training trial and return metrics.
    
    Internal function used by search strategies.
    Sets ALL hyperparameters explicitly from config, then trial_config overrides specific ones.
    """
    # Start with ALL training hyperparameters from config (explicit baseline)
    # This prevents Ultralytics from using its own defaults
    train_args = {
        # Core settings
        "tables": tables,
        "name": run_name,
        "epochs": epochs,
        "imgsz": 640,  # Fixed by competition
        "batch": 64,   # Fixed batch size for tuning
        "device": cfg.training.device,
        "workers": cfg.training.workers,
        "val": True,
        "project": str(cfg.paths.abs_runs_dir),
        
        # Optimizer settings - MUST be explicit to avoid 'auto' behavior
        "optimizer": cfg.training.optimizer,
        "lr0": cfg.training.lr0,
        "lrf": cfg.training.lrf,
        "momentum": cfg.training.momentum,
        "weight_decay": cfg.training.weight_decay,
        
        # Warmup
        "warmup_epochs": cfg.training.warmup_epochs,
        "warmup_momentum": cfg.training.warmup_momentum,
        "warmup_bias_lr": cfg.training.warmup_bias_lr,
        
        # Loss weights
        "box": cfg.training.box,
        "cls": cfg.training.cls,
        "dfl": cfg.training.dfl,
        
        # Regularization
        "dropout": cfg.training.dropout,
        "label_smoothing": cfg.training.label_smoothing,
        
        # Training behavior
        "patience": cfg.training.patience,
        "plots": cfg.training.plots,
    }
    
    # Add augmentation settings from config
    train_args.update(cfg.augmentation.to_train_args())
    
    # NOW apply trial-specific overrides (these are what we're testing)
    train_args.update(trial_config)
    
    # Setup 3LC tracking
    settings = Settings(
        project_name=cfg.tlc.project_name,
        run_name=run_name,
        run_description=f"Search trial: {trial_config}",
    )
    train_args["settings"] = settings
    
    # Train
    model = YOLO("yolov8n.pt")
    results = model.train(**train_args)
    
    # Extract metrics
    metrics_dict = results.results_dict
    return {
        "map50": metrics_dict.get("metrics/mAP50(B)", 0.0),
        "map50_95": metrics_dict.get("metrics/mAP50-95(B)", 0.0),
        "precision": metrics_dict.get("metrics/precision(B)", 0.0),
        "recall": metrics_dict.get("metrics/recall(B)", 0.0),
    }


def random_search(
    tables: Dict[str, tlc.Table],
    params: List[str],
    n_trials: int = 10,
    epochs_per_trial: int = 20,
    base_config: Optional[Dict[str, Any]] = None,
    cfg: Config = default_config,
    verbose: bool = True,
) -> SearchResult:
    """
    Random hyperparameter search.
    
    Randomly samples parameter values from defined search spaces.
    Good for initial exploration of the parameter space.
    
    Args:
        tables: Dict with 'train' and 'val' 3LC tables
        params: List of parameter names to search (from SEARCH_SPACES)
        n_trials: Number of random configurations to try
        epochs_per_trial: Training epochs per trial
        base_config: Base configuration (non-searched params)
        cfg: Config object for paths and project settings
        verbose: Print progress
        
    Returns:
        SearchResult with all trials
        
    Example:
        results = random_search(
            tables=tables,
            params=['lr0', 'optimizer', 'weight_decay'],
            n_trials=10,
            epochs_per_trial=20,
        )
        print(results.summary())
    """
    if verbose:
        print("=" * 70)
        print(f"RANDOM SEARCH: {n_trials} trials")
        print(f"Parameters: {', '.join(params)}")
        print("=" * 70)
    
    search_result = SearchResult(search_type="random", params_searched=params)
    
    if base_config is None:
        base_config = {}
    
    # PRE-SAMPLE all configurations BEFORE any training
    # This is critical because YOLO training sets random.seed(0), 
    # which would reset our random state between trials!
    all_sampled = [sample_params(params) for _ in range(n_trials)]
    
    for trial in range(n_trials):
        # Use pre-sampled parameters
        sampled = all_sampled[trial]
        trial_config = {**base_config, **sampled}
        
        run_name = f"random_search_t{trial + 1:02d}"
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"Trial {trial + 1}/{n_trials}: {run_name}")
            for p in params:
                print(f"  {p}: {sampled[p]}")
        
        # Run trial
        metrics = _run_trial(tables, trial_config, run_name, epochs_per_trial, cfg)
        search_result.add_trial(run_name, trial_config, metrics)
        
        if verbose:
            print(f"  → mAP@0.5: {metrics['map50']:.4f}")
            print(f"  Best so far: {search_result.best_map50:.4f}")
    
    if verbose:
        print("\n" + search_result.summary())
    
    return search_result


def grid_search(
    tables: Dict[str, tlc.Table],
    param_grid: Dict[str, List[Any]],
    epochs_per_trial: int = 20,
    base_config: Optional[Dict[str, Any]] = None,
    cfg: Config = default_config,
    verbose: bool = True,
) -> SearchResult:
    """
    Grid hyperparameter search.
    
    Evaluates all combinations of specified parameter values.
    Good for focused refinement after random search identifies promising regions.
    
    Args:
        tables: Dict with 'train' and 'val' 3LC tables
        param_grid: Dict mapping param names to lists of values to try
        epochs_per_trial: Training epochs per trial
        base_config: Base configuration
        cfg: Config object
        verbose: Print progress
        
    Returns:
        SearchResult with all trials
        
    Example:
        results = grid_search(
            tables=tables,
            param_grid={
                'lr0': [0.005, 0.01, 0.02],
                'optimizer': ['SGD', 'AdamW'],
            },
            epochs_per_trial=30,
        )
    """
    # Generate all combinations
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    combinations = list(itertools.product(*values))
    n_trials = len(combinations)
    
    if verbose:
        print("=" * 70)
        print(f"GRID SEARCH: {n_trials} combinations")
        print(f"Parameters: {', '.join(keys)}")
        for k, v in param_grid.items():
            print(f"  {k}: {v}")
        print("=" * 70)
    
    search_result = SearchResult(search_type="grid", params_searched=keys)
    
    if base_config is None:
        base_config = {}
    
    for trial, combo in enumerate(combinations):
        grid_config = dict(zip(keys, combo))
        trial_config = {**base_config, **grid_config}
        
        # Create descriptive run name (no = or . allowed in 3LC names)
        def sanitize(v):
            return str(v).replace(".", "p").replace("=", "-")
        param_str = "_".join(f"{k}-{sanitize(v)}" for k, v in grid_config.items())
        run_name = f"grid_t{trial + 1:02d}_{param_str[:40]}"
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"Trial {trial + 1}/{n_trials}")
            for k, v in grid_config.items():
                print(f"  {k}: {v}")
        
        # Run trial
        metrics = _run_trial(tables, trial_config, run_name, epochs_per_trial, cfg)
        search_result.add_trial(run_name, trial_config, metrics)
        
        if verbose:
            print(f"  → mAP@0.5: {metrics['map50']:.4f}")
    
    if verbose:
        print("\n" + search_result.summary())
    
    return search_result


# =============================================================================
# SUGGESTED SEARCHES
# =============================================================================
# A few well-tested search configurations as starting points

SUGGESTED_GRIDS: Dict[str, Dict[str, List[Any]]] = {
    # Quick LR sweep - usually most impactful
    "lr_sweep": {
        "lr0": [0.001, 0.005, 0.01, 0.02, 0.05],
    },
    
    # Optimizer comparison
    "optimizer_compare": {
        "optimizer": ["SGD", "Adam", "AdamW"],
        "lr0": [0.01],
    },
    
    # Core hyperparameters
    "core_hparams": {
        "lr0": [0.005, 0.01, 0.02],
        "optimizer": ["SGD", "AdamW"],
        "weight_decay": [0.0005, 0.001],
    },
    
    # Augmentation intensity
    "augmentation": {
        "mosaic": [0.5, 1.0],
        "mixup": [0.0, 0.1],
        "copy_paste": [0.0, 0.1],
    },
}


def get_suggested_grid(name: str) -> Dict[str, List[Any]]:
    """
    Get a suggested search grid by name.
    
    Available: lr_sweep, optimizer_compare, core_hparams, augmentation
    """
    if name not in SUGGESTED_GRIDS:
        available = ", ".join(SUGGESTED_GRIDS.keys())
        raise ValueError(f"Unknown grid '{name}'. Available: {available}")
    return SUGGESTED_GRIDS[name].copy()


def list_search_spaces() -> None:
    """Print available search spaces with descriptions."""
    print("=" * 70)
    print("AVAILABLE SEARCH SPACES")
    print("=" * 70)
    
    print(f"\n{'Parameter':<20} {'Type':<12} {'Range/Choices':<25} {'Default'}")
    print("-" * 70)
    
    for name, space in SEARCH_SPACES.items():
        stype = space["type"]
        default = space["default"]
        
        if stype == "categorical":
            range_str = str(space["choices"])
        elif stype in ("uniform", "log_uniform"):
            range_str = f"[{space['low']}, {space['high']}]"
        else:
            range_str = "?"
        
        print(f"{name:<20} {stype:<12} {range_str:<25} {default}")
    
    print("\n" + "=" * 70)
    print("SUGGESTED SEARCH GRIDS")
    print("=" * 70)
    
    for name, grid in SUGGESTED_GRIDS.items():
        n_combos = 1
        for v in grid.values():
            n_combos *= len(v)
        params = ", ".join(grid.keys())
        print(f"\n  {name}:")
        print(f"    Parameters: {params}")
        print(f"    Combinations: {n_combos}")
    
    print("=" * 70)


# =============================================================================
# AUGMENTATION SEARCH (Specialized)
# =============================================================================

def search_augmentation(
    tables: Dict[str, tlc.Table],
    n_trials: int = 8,
    epochs_per_trial: int = 20,
    base_config: Optional[Dict[str, Any]] = None,
    cfg: Config = default_config,
    verbose: bool = True,
) -> SearchResult:
    """
    Specialized search for augmentation parameters.
    
    Searches over mosaic, mixup, copy_paste, scale, and degrees.
    Useful for finding optimal augmentation strategy for your dataset.
    
    Args:
        tables: Dict with 'train' and 'val' tables
        n_trials: Number of random configurations
        epochs_per_trial: Training epochs per trial
        base_config: Base config (e.g., hyperparameters from Stage 2) to use for all trials
        cfg: Config object
        verbose: Print progress
        
    Returns:
        SearchResult with augmentation experiments
    """
    aug_params = ["mosaic", "mixup", "copy_paste", "scale", "degrees", "hsv_s", "hsv_v"]
    
    return random_search(
        tables=tables,
        params=aug_params,
        n_trials=n_trials,
        epochs_per_trial=epochs_per_trial,
        base_config=base_config,
        cfg=cfg,
        verbose=verbose,
    )


def compare_augmentation_presets(
    tables: Dict[str, tlc.Table],
    epochs_per_preset: int = 30,
    cfg: Config = default_config,
    verbose: bool = True,
) -> SearchResult:
    """
    Compare the three augmentation presets (minimal, moderate, aggressive).
    
    Useful for quickly determining which augmentation level works best
    for your dataset before doing finer-grained search.
    """
    presets = {
        "minimal": AugmentationConfig.minimal().to_train_args(),
        "moderate": AugmentationConfig.moderate().to_train_args(),
        "aggressive": AugmentationConfig.aggressive().to_train_args(),
        "small_objects": AugmentationConfig.small_objects().to_train_args(),
        "class_imbalance": AugmentationConfig.class_imbalance().to_train_args(),
        "fine_tune": AugmentationConfig.fine_tune().to_train_args()
    }
    
    if verbose:
        print("=" * 70)
        print("AUGMENTATION PRESET COMPARISON")
        print("=" * 70)
    
    search_result = SearchResult(
        search_type="preset_comparison",
        params_searched=["augmentation_preset"],
    )
    
    for preset_name, aug_config in presets.items():
        run_name = f"aug_preset_{preset_name}"
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"Testing preset: {preset_name}")
        
        metrics = _run_trial(tables, aug_config, run_name, epochs_per_preset, cfg)
        
        # Store preset name in config for results
        config_with_name = {"preset": preset_name, **aug_config}
        search_result.add_trial(run_name, config_with_name, metrics)
        
        if verbose:
            print(f"  → mAP@0.5: {metrics['map50']:.4f}")
    
    if verbose:
        print("\n" + search_result.summary())
    
    return search_result