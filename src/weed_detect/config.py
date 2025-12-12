"""
config.py - Central Configuration for Cotton Weed Detection

All experiment settings in one place. Configuration is organized into dataclasses
with preset class methods for common configurations.

Design Philosophy:
- Few presets, many knobs: Rather than many presets, we provide a few well-tested
  configurations and expose all parameters for customization
- Presets as class methods: AugmentationConfig.moderate() returns a configured instance
- YAML support: Load/save configurations for reproducibility

Competition Rules Reminder:
    - YOLOv8n ONLY (enforced)
    - 640 input size (fixed)
    - No ensembles or larger models
"""

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Dict, Any, Union
import os


def get_project_root() -> Path:
    """
    Find the project root by looking for pyproject.toml.
    Falls back to current working directory if not found.
    """
    current = Path(__file__).resolve().parent
    for parent in [current] + list(current.parents):
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


PROJECT_ROOT = get_project_root()


@dataclass
class PathConfig:
    """
    File and directory paths relative to project root.
    
    Directory structure:
        project_root/
        ├── data/           # Dataset files
        ├── configs/        # Configuration files  
        ├── models/         # Pretrained weights
        ├── outputs/        # Predictions and submissions
        └── runs/           # Training artifacts
    """
    data_dir: Path = Path("data")
    configs_dir: Path = Path("configs")
    models_dir: Path = Path("models")
    outputs_dir: Path = Path("outputs")
    runs_dir: Path = Path("runs")
    
    # Dataset structure (relative to data_dir)
    dataset_yaml: Path = Path("dataset.yaml")
    train_images: Path = Path("train/images")
    train_labels: Path = Path("train/labels")
    val_images: Path = Path("val/images")
    val_labels: Path = Path("val/labels")
    test_images: Path = Path("test/images")
    
    # Output subdirectories
    predictions_dir: Path = Path("predictions")
    submissions_dir: Path = Path("submissions")
    submission_file: str = "submission.csv"
    
    # Pretrained weights
    pretrained_weights: Path = Path("yolov8n.pt")
    
    def __post_init__(self):
        for attr_name, attr_type in self.__annotations__.items():
            value = getattr(self, attr_name)
            if attr_type == Path and isinstance(value, str):
                setattr(self, attr_name, Path(value))
    
    # Absolute path properties
    @property
    def abs_data_dir(self) -> Path:
        return PROJECT_ROOT / self.data_dir
    
    @property
    def abs_dataset_yaml(self) -> Path:
        return self.abs_data_dir / self.dataset_yaml
    
    @property
    def abs_train_images(self) -> Path:
        return self.abs_data_dir / self.train_images
    
    @property
    def abs_train_labels(self) -> Path:
        return self.abs_data_dir / self.train_labels
    
    @property
    def abs_val_images(self) -> Path:
        return self.abs_data_dir / self.val_images
    
    @property
    def abs_val_labels(self) -> Path:
        return self.abs_data_dir / self.val_labels
    
    @property
    def abs_test_images(self) -> Path:
        return self.abs_data_dir / self.test_images
    
    @property
    def abs_outputs_dir(self) -> Path:
        return PROJECT_ROOT / self.outputs_dir
    
    @property
    def abs_predictions_dir(self) -> Path:
        return self.abs_outputs_dir / self.predictions_dir
    
    @property
    def abs_submissions_dir(self) -> Path:
        return self.abs_outputs_dir / self.submissions_dir
    
    @property
    def abs_runs_dir(self) -> Path:
        return PROJECT_ROOT / self.runs_dir
    
    @property
    def abs_pretrained_weights(self) -> Path:
        return PROJECT_ROOT / self.models_dir / self.pretrained_weights


@dataclass
class TLCConfig:
    """3LC project and table configuration."""
    project_name: str = "kaggle_cotton_weed_detection"
    dataset_name: str = "cotton_weed_det3"
    train_table_url: Optional[str] = None
    val_table_url: Optional[str] = None
    image_embeddings_dim: int = 2


@dataclass
class AugmentationConfig:
    """
    Data augmentation settings for YOLOv8 training.
    
    Use preset class methods for tested configurations, or customize individual parameters.
    
    Example:
        # Use a preset
        aug = AugmentationConfig.moderate()
        
        # Customize from preset
        aug = AugmentationConfig.moderate()
        aug.mosaic = 0.5  # Reduce mosaic
        
        # Or build from scratch
        aug = AugmentationConfig(mosaic=1.0, mixup=0.1, fliplr=0.5)
    """
    # Master switch
    enabled: bool = True
    
    # Mosaic: Combines 4 images (excellent for small objects and scale variation)
    mosaic: float = 1.0
    close_mosaic: int = 10  # Disable mosaic for last N epochs
    
    # Mixup: Blends two images (improves generalization)
    mixup: float = 0.0
    
    # Copy-paste: Copies objects between images (helps with class imbalance)
    copy_paste: float = 0.0
    
    # HSV color augmentation (lighting/weather variation)
    hsv_h: float = 0.015  # Hue - keep small to preserve plant color
    hsv_s: float = 0.7    # Saturation
    hsv_v: float = 0.4    # Value/brightness
    
    # Geometric transforms
    degrees: float = 0.0      # Rotation (+/- degrees)
    translate: float = 0.1    # Translation (fraction of image)
    scale: float = 0.5        # Scale variation
    shear: float = 0.0        # Shear (degrees)
    perspective: float = 0.0  # Perspective warp
    
    # Flip (horizontal safe, vertical not recommended for plants)
    fliplr: float = 0.5  # Horizontal flip
    flipud: float = 0.0  # Vertical flip - disabled for agriculture
    
    # Erasing (random patches, helps with occlusion)
    erasing: float = 0.0
    
    def to_train_args(self) -> Dict[str, Any]:
        """Convert to kwargs for model.train() if augmentation enabled."""
        if not self.enabled:
            return {}
        
        return {
            "mosaic": self.mosaic,
            "close_mosaic": self.close_mosaic,
            "mixup": self.mixup,
            "copy_paste": self.copy_paste,
            "hsv_h": self.hsv_h,
            "hsv_s": self.hsv_s,
            "hsv_v": self.hsv_v,
            "degrees": self.degrees,
            "translate": self.translate,
            "scale": self.scale,
            "shear": self.shear,
            "perspective": self.perspective,
            "fliplr": self.fliplr,
            "flipud": self.flipud,
            "erasing": self.erasing,
        }
    
    # === PRESET CLASS METHODS ===
    
    @classmethod
    def minimal(cls) -> "AugmentationConfig":
        """
        Minimal augmentation for baseline experiments.
        Only horizontal flip, no other transforms.
        Use this to establish baseline performance.
        """
        return cls(
            enabled=True,
            mosaic=0.0,
            mixup=0.0,
            copy_paste=0.0,
            hsv_h=0.0,
            hsv_s=0.0,
            hsv_v=0.0,
            degrees=0.0,
            translate=0.0,
            scale=0.0,
            shear=0.0,
            fliplr=0.5,
            flipud=0.0,
        )
    
    @classmethod
    def moderate(cls) -> "AugmentationConfig":
        """
        Balanced augmentation - recommended default.
        Good mix of spatial and color transforms without being too aggressive.
        """
        return cls(
            enabled=True,
            mosaic=1.0,
            close_mosaic=10,
            mixup=0.05,
            copy_paste=0.0,
            hsv_h=0.015,
            hsv_s=0.5,
            hsv_v=0.3,
            degrees=10.0,
            translate=0.1,
            scale=0.5,
            shear=2.0,
            fliplr=0.5,
            flipud=0.0,
        )
    
    @classmethod
    def aggressive(cls) -> "AugmentationConfig":
        """
        Strong augmentation for maximum regularization.
        Use when overfitting or with small datasets.
        Includes copy-paste for class balancing.
        """
        return cls(
            enabled=True,
            mosaic=1.0,
            close_mosaic=15,
            mixup=0.15,
            copy_paste=0.15,
            hsv_h=0.02,
            hsv_s=0.7,
            hsv_v=0.4,
            degrees=15.0,
            translate=0.15,
            scale=0.7,
            shear=5.0,
            fliplr=0.5,
            flipud=0.0,
            erasing=0.1,
        )
    
    @classmethod
    def light(cls) -> "AugmentationConfig":
        """
        Light augmentation for initial experiments after baseline.
        Gentle transforms to avoid overfitting without heavy distortion.
        """
        return cls(
            enabled=True,
            mosaic=0.5,
            close_mosaic=5,
            mixup=0.0,
            copy_paste=0.0,
            hsv_h=0.01,
            hsv_s=0.3,
            hsv_v=0.2,
            degrees=5.0,
            translate=0.05,
            scale=0.25,
            shear=0.0,
            fliplr=0.5,
            flipud=0.0,
        )
    
    @classmethod
    def small_objects(cls) -> "AugmentationConfig":
        """
        Optimized for small weed detection (Carpetweed).
        High scale variation and mosaic for multi-scale detection.
        Disabled mixup to preserve small object details.
        """
        return cls(
            enabled=True,
            mosaic=1.0,
            close_mosaic=5,
            mixup=0.0,
            copy_paste=0.15,
            hsv_h=0.015,
            hsv_s=0.5,
            hsv_v=0.3,
            degrees=10.0,
            translate=0.1,
            scale=0.9,
            shear=2.0,
            fliplr=0.5,
            flipud=0.0,
        )
    
    @classmethod
    def class_imbalance(cls) -> "AugmentationConfig":
        """
        Heavy copy-paste for imbalanced class distributions.
        Artificially balances minority class instances.
        """
        return cls(
            enabled=True,
            mosaic=1.0,
            close_mosaic=10,
            mixup=0.1,
            copy_paste=0.3,
            hsv_h=0.015,
            hsv_s=0.5,
            hsv_v=0.3,
            degrees=10.0,
            translate=0.1,
            scale=0.5,
            shear=2.0,
            fliplr=0.5,
            flipud=0.0,
        )
    
    @classmethod
    def lighting_robust(cls) -> "AugmentationConfig":
        """
        Emphasizes photometric augmentation for lighting variability.
        Higher HSV variations to handle different lighting conditions.
        """
        return cls(
            enabled=True,
            mosaic=1.0,
            close_mosaic=10,
            mixup=0.0,
            copy_paste=0.0,
            hsv_h=0.02,
            hsv_s=0.8,
            hsv_v=0.5,
            degrees=10.0,
            translate=0.1,
            scale=0.5,
            shear=2.0,
            fliplr=0.5,
            flipud=0.0,
        )
    
    @classmethod
    def fine_tune(cls) -> "AugmentationConfig":
        """
        Minimal augmentation for fine-tuning after label corrections.
        Conservative transforms to let model learn from fixed labels.
        """
        return cls(
            enabled=True,
            mosaic=0.5,
            close_mosaic=3,
            mixup=0.0,
            copy_paste=0.0,
            hsv_h=0.01,
            hsv_s=0.2,
            hsv_v=0.2,
            degrees=5.0,
            translate=0.05,
            scale=0.2,
            shear=0.0,
            fliplr=0.5,
            flipud=0.0,
        )


@dataclass 
class TrainingConfig:
    """
    Training hyperparameters.
    
    Use preset class methods for tested configurations, or customize.
    
    Example:
        # Use a preset
        train_cfg = TrainingConfig.baseline()
        
        # Override specific values
        train_cfg.epochs = 100
        train_cfg.lr0 = 0.005
    """
    # Run identification
    run_name: str = "yolov8n_baseline"
    run_description: str = "Baseline training run"
    
    # Core hyperparameters
    epochs: int = 50
    batch_size: int = 16
    image_size: int = 640  # FIXED by competition
    
    # Optimizer
    optimizer: str = "AdamW"  # SGD, Adam, AdamW, NAdam, RAdam
    lr0: float = 0.01        # Initial learning rate
    lrf: float = 0.01        # Final LR = lr0 * lrf
    momentum: float = 0.937  # SGD momentum / Adam beta1
    weight_decay: float = 0.0005
    
    # Warmup
    warmup_epochs: float = 3.0
    warmup_momentum: float = 0.8
    warmup_bias_lr: float = 0.1
    
    # Training behavior
    patience: int = 20       # Early stopping
    workers: int = 4
    device: Union[int, str] = 0
    
    # Loss weights
    box: float = 7.5         # Box loss weight
    cls: float = 0.5         # Classification loss weight
    dfl: float = 1.5         # Distribution focal loss weight
    
    # Regularization
    dropout: float = 0.0
    label_smoothing: float = 0.0
    
    # Validation
    val: bool = True
    plots: bool = True
    
    # === PRESET CLASS METHODS ===
    
    @classmethod
    def baseline(cls, run_name: str = "yolov8n_baseline") -> "TrainingConfig":
        """Standard starting configuration."""
        return cls(
            run_name=run_name,
            run_description="Baseline training",
            optimizer="AdamW",
            lr0=0.01,
            lrf=0.01,
            epochs=50,
            batch_size=16,
            patience=20,
        )
    
    @classmethod
    def regularized(cls, run_name: str = "yolov8n_regularized") -> "TrainingConfig":
        """
        Heavy regularization for small datasets or overfitting.
        Higher weight decay, dropout, and label smoothing.
        """
        return cls(
            run_name=run_name,
            run_description="Regularized training",
            optimizer="AdamW",
            lr0=0.01,
            lrf=0.001,
            epochs=100,
            batch_size=16,
            patience=30,
            weight_decay=0.01,
            dropout=0.1,
            label_smoothing=0.05,
        )


@dataclass
class InferenceConfig:
    """Inference/prediction settings."""
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.7
    max_det: int = 300
    device: Union[int, str] = 0


@dataclass
class Config:
    """
    Master configuration combining all settings.
    
    Usage:
        cfg = Config()
        cfg.training.epochs = 100
        cfg.augmentation = AugmentationConfig.aggressive()
    """
    paths: PathConfig = field(default_factory=PathConfig)
    tlc: TLCConfig = field(default_factory=TLCConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig.moderate)
    training: TrainingConfig = field(default_factory=TrainingConfig.baseline)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    
    # Class information (fixed for competition)
    class_names: tuple = ("Carpetweed", "Morning Glory", "Palmer Amaranth")
    num_classes: int = 3
    
    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> "Config":
        """Load configuration from YAML file."""
        import yaml
        
        with open(yaml_path, "r") as f:
            yaml_config = yaml.safe_load(f) or {}
        
        cfg = cls()
        
        section_map = {
            "paths": cfg.paths,
            "tlc": cfg.tlc,
            "augmentation": cfg.augmentation,
            "training": cfg.training,
            "inference": cfg.inference,
        }
        
        for section_name, section_obj in section_map.items():
            if section_name in yaml_config:
                for key, value in yaml_config[section_name].items():
                    if hasattr(section_obj, key):
                        if isinstance(getattr(section_obj, key), Path):
                            value = Path(value)
                        setattr(section_obj, key, value)
        
        return cfg
    
    def to_yaml(self, yaml_path: Union[str, Path]) -> None:
        """Save configuration to YAML file."""
        import yaml
        
        def convert_paths(obj):
            if isinstance(obj, Path):
                return str(obj)
            elif isinstance(obj, dict):
                return {k: convert_paths(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_paths(v) for v in obj]
            return obj
        
        config_dict = {
            "paths": convert_paths(asdict(self.paths)),
            "tlc": asdict(self.tlc),
            "augmentation": asdict(self.augmentation),
            "training": asdict(self.training),
            "inference": asdict(self.inference),
            "class_names": list(self.class_names),
        }
        
        Path(yaml_path).parent.mkdir(parents=True, exist_ok=True)
        with open(yaml_path, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)


# Default instance
default_config = Config()


def get_config(yaml_path: Optional[Union[str, Path]] = None, **overrides) -> Config:
    """
    Create a Config instance, optionally loading from YAML.
    
    Args:
        yaml_path: Optional YAML config file path
        **overrides: Nested dict overrides (e.g., training={"epochs": 100})
    """
    if yaml_path and Path(yaml_path).exists():
        cfg = Config.from_yaml(yaml_path)
    else:
        cfg = Config()
    
    for section_name, section_overrides in overrides.items():
        if hasattr(cfg, section_name) and isinstance(section_overrides, dict):
            section = getattr(cfg, section_name)
            for key, value in section_overrides.items():
                if hasattr(section, key):
                    setattr(section, key, value)
    
    return cfg