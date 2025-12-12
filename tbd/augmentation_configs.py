"""
Augmentation Configurations for Cotton Weed Detection
=====================================================

This module provides curated augmentation presets for YOLOv8 training on agricultural
imagery. Each preset is designed with domain-specific considerations:

1. Physical plausibility (plants grow upward, lighting varies by time/weather)
2. Edge device deployment (must work on inference without TTA)
3. Small object detection (weeds can be quite small relative to image)

Usage:
    from augmentation_configs import get_augmentation_config, PRESETS
    
    # Get a preset configuration
    config = get_augmentation_config('moderate')
    
    # Use in YOLOv8 training
    model.train(tables=tables, **config, epochs=50)
"""

from typing import Dict, Any, Optional
from dataclasses import dataclass, field, asdict


@dataclass
class AugmentationConfig:
    """
    Encapsulates YOLOv8 augmentation hyperparameters with domain-specific defaults.
    
    Attributes are grouped by transformation type for clarity.
    """
    # === Geometric Transforms ===
    # Rotation: Moderate values work well; extreme rotation creates unrealistic views
    degrees: float = 10.0  # Max rotation degrees (+/-)
    
    # Translation: Shift image to simulate different framing
    translate: float = 0.1  # Fraction of image size
    
    # Scale: Important for weed size variation across growth stages
    scale: float = 0.5  # Scale factor variance (+/- this fraction)
    
    # Shear: Light shearing simulates perspective distortion
    shear: float = 2.0  # Shear angle in degrees
    
    # Perspective: Simulates camera angle variation
    perspective: float = 0.0  # Disabled by default; can cause issues with small objects
    
    # Flipping: Horizontal is physically valid; vertical inverts plants unnaturally
    fliplr: float = 0.5  # Horizontal flip probability
    flipud: float = 0.0  # Vertical flip probability (disabled for agriculture)
    
    # === Color/Photometric Transforms ===
    # HSV adjustments simulate lighting variation (time of day, weather, camera)
    hsv_h: float = 0.015  # Hue shift (keep small to preserve green plant color)
    hsv_s: float = 0.7    # Saturation variation
    hsv_v: float = 0.4    # Value/brightness variation
    
    # === Composite Augmentations ===
    # Mosaic: Combines 4 images; excellent for small object detection
    mosaic: float = 1.0  # Probability of mosaic augmentation
    
    # Mixup: Blends two images; helps generalization
    mixup: float = 0.0  # Probability of mixup (off by default; can blur details)
    
    # Copy-paste: Copies objects from one image to another
    # Excellent for rare classes or to increase object density
    copy_paste: float = 0.0  # Probability of copy-paste augmentation
    
    # === Image Quality Transforms ===
    # Blur: Simulates motion or focus issues (use sparingly)
    blur: float = 0.0  # Kernel size for blur augmentation
    
    # Grayscale: Convert to grayscale (not recommended for color-dependent detection)
    grayscale: float = 0.0  # Probability of grayscale conversion
    
    # === Cutout/Erasing ===
    # Erasing: Random rectangular patches deleted; can help with occlusion robustness
    erasing: float = 0.0  # Probability of random erasing
    
    # === Advanced/YOLO-specific ===
    # Close mosaic: Epochs before end to disable mosaic for fine-tuning
    close_mosaic: int = 10  # Disable mosaic for last N epochs
    
    # Auto augment: Use YOLO's AutoAugment policy
    auto_augment: str = "randaugment"  # 'randaugment', 'autoaugment', 'augmix', or ''
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for unpacking into model.train()"""
        return asdict(self)
    
    def update(self, **kwargs) -> 'AugmentationConfig':
        """Return a new config with updated values"""
        current = asdict(self)
        current.update(kwargs)
        return AugmentationConfig(**current)


# =============================================================================
# PRESET CONFIGURATIONS
# =============================================================================
# Each preset targets a specific training scenario

PRESETS: Dict[str, AugmentationConfig] = {
    
    # -------------------------------------------------------------------------
    # MINIMAL: Conservative augmentations for establishing baseline
    # Use this first to understand model behavior without augmentation complexity
    # -------------------------------------------------------------------------
    'minimal': AugmentationConfig(
        degrees=0.0,
        translate=0.0,
        scale=0.0,
        shear=0.0,
        fliplr=0.5,      # Horizontal flip is always safe
        flipud=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        mosaic=0.0,      # No mosaic
        mixup=0.0,
        copy_paste=0.0,
        auto_augment='',
    ),
    
    # -------------------------------------------------------------------------
    # LIGHT: Gentle augmentations for smaller datasets or initial experiments
    # Good starting point after baseline
    # -------------------------------------------------------------------------
    'light': AugmentationConfig(
        degrees=5.0,
        translate=0.05,
        scale=0.25,
        shear=0.0,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.01,
        hsv_s=0.3,
        hsv_v=0.2,
        mosaic=0.5,      # 50% mosaic probability
        mixup=0.0,
        copy_paste=0.0,
        close_mosaic=5,
        auto_augment='',
    ),
    
    # -------------------------------------------------------------------------
    # MODERATE: Balanced augmentation for general use
    # Recommended for most training runs after baseline
    # -------------------------------------------------------------------------
    'moderate': AugmentationConfig(
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        shear=2.0,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.3,
        mosaic=1.0,      # Full mosaic
        mixup=0.05,      # Light mixup
        copy_paste=0.0,
        close_mosaic=10,
        auto_augment='randaugment',
    ),
    
    # -------------------------------------------------------------------------
    # AGGRESSIVE: Strong augmentations for maximum regularization
    # Use when overfitting is a problem or dataset is very small
    # -------------------------------------------------------------------------
    'aggressive': AugmentationConfig(
        degrees=15.0,
        translate=0.15,
        scale=0.7,
        shear=5.0,
        fliplr=0.5,
        flipud=0.0,       # Still no vertical flip
        hsv_h=0.02,
        hsv_s=0.7,
        hsv_v=0.4,
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.1,   # Enable copy-paste for class balance
        close_mosaic=15,
        auto_augment='randaugment',
        erasing=0.1,      # Random erasing for occlusion robustness
    ),
    
    # -------------------------------------------------------------------------
    # SMALL_OBJECTS: Optimized for detecting small weeds (like Carpetweed)
    # Emphasis on scale variation and mosaic for small object handling
    # -------------------------------------------------------------------------
    'small_objects': AugmentationConfig(
        degrees=10.0,
        translate=0.1,
        scale=0.9,        # Large scale variation to see objects at many sizes
        shear=2.0,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.3,
        mosaic=1.0,       # Mosaic is crucial for small objects
        mixup=0.0,        # Mixup can blur small objects
        copy_paste=0.15,  # Copy-paste to increase small object instances
        close_mosaic=5,   # Keep mosaic longer
        auto_augment='',
    ),
    
    # -------------------------------------------------------------------------
    # CLASS_IMBALANCE: Designed for imbalanced class distributions
    # Heavy use of copy-paste to artificially balance classes
    # -------------------------------------------------------------------------
    'class_imbalance': AugmentationConfig(
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        shear=2.0,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.3,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.3,   # High copy-paste to increase minority class instances
        close_mosaic=10,
        auto_augment='randaugment',
    ),
    
    # -------------------------------------------------------------------------
    # LIGHTING_ROBUST: Emphasizes photometric augmentations
    # For datasets with high lighting variability
    # -------------------------------------------------------------------------
    'lighting_robust': AugmentationConfig(
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        shear=2.0,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.02,       # More hue variation
        hsv_s=0.8,        # High saturation variation
        hsv_v=0.5,        # High brightness variation
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
        close_mosaic=10,
        auto_augment='autoaugment',  # AutoAugment includes color transforms
    ),
    
    # -------------------------------------------------------------------------
    # FINE_TUNE: Minimal augmentation for fine-tuning on corrected labels
    # Use after fixing data quality issues in 3LC Dashboard
    # -------------------------------------------------------------------------
    'fine_tune': AugmentationConfig(
        degrees=5.0,
        translate=0.05,
        scale=0.2,
        shear=0.0,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.01,
        hsv_s=0.2,
        hsv_v=0.2,
        mosaic=0.5,
        mixup=0.0,
        copy_paste=0.0,
        close_mosaic=3,
        auto_augment='',
    ),
}


def get_augmentation_config(preset: str = 'moderate', **overrides) -> Dict[str, Any]:
    """
    Retrieve an augmentation configuration preset with optional overrides.
    
    Args:
        preset: Name of the preset ('minimal', 'light', 'moderate', 'aggressive',
                'small_objects', 'class_imbalance', 'lighting_robust', 'fine_tune')
        **overrides: Any augmentation parameter to override
        
    Returns:
        Dictionary of augmentation parameters ready for model.train()
        
    Example:
        # Get moderate preset with increased mosaic
        config = get_augmentation_config('moderate', mosaic=1.0, epochs=100)
        model.train(tables=tables, **config)
    """
    if preset not in PRESETS:
        available = ', '.join(PRESETS.keys())
        raise ValueError(f"Unknown preset '{preset}'. Available: {available}")
    
    config = PRESETS[preset].to_dict()
    config.update(overrides)
    return config


def list_presets() -> None:
    """Print available presets with descriptions."""
    descriptions = {
        'minimal': 'No augmentation except horizontal flip (baseline)',
        'light': 'Gentle augmentations for initial experiments',
        'moderate': 'Balanced augmentation (recommended default)',
        'aggressive': 'Strong regularization for small datasets',
        'small_objects': 'Optimized for small weed detection (Carpetweed)',
        'class_imbalance': 'Heavy copy-paste for class balancing',
        'lighting_robust': 'Emphasizes color/lighting variation',
        'fine_tune': 'Minimal augmentation for fine-tuning',
    }
    
    print("=" * 70)
    print("AVAILABLE AUGMENTATION PRESETS")
    print("=" * 70)
    for name, desc in descriptions.items():
        print(f"  {name:20s} - {desc}")
    print("=" * 70)


# =============================================================================
# ALBUMENTATIONS INTEGRATION (Optional Advanced Augmentations)
# =============================================================================
# For augmentations not available in YOLO, you can use Albumentations
# Note: Requires additional setup with YOLO dataset pipeline

def get_albumentations_transform(preset: str = 'moderate'):
    """
    Get an Albumentations transform pipeline for advanced augmentations.
    
    This is optional and requires modifying the YOLO data loading pipeline.
    Use only if you need augmentations not available in native YOLO.
    
    Requires: pip install albumentations
    
    Returns:
        albumentations.Compose object
    """
    try:
        import albumentations as A
    except ImportError:
        raise ImportError("Install albumentations: pip install albumentations")
    
    presets = {
        'light': A.Compose([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
            A.GaussNoise(var_limit=(5, 20), p=0.1),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'])),
        
        'moderate': A.Compose([
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=10, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=30, val_shift_limit=20, p=0.3),
            A.GaussNoise(var_limit=(5, 30), p=0.2),
            A.MotionBlur(blur_limit=3, p=0.1),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'])),
        
        'aggressive': A.Compose([
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.15, scale_limit=0.3, rotate_limit=15, p=0.7),
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=40, val_shift_limit=30, p=0.5),
            A.OneOf([
                A.GaussNoise(var_limit=(10, 50)),
                A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.3)),
            ], p=0.3),
            A.OneOf([
                A.MotionBlur(blur_limit=5),
                A.MedianBlur(blur_limit=3),
                A.GaussianBlur(blur_limit=3),
            ], p=0.2),
            A.CLAHE(clip_limit=2.0, p=0.2),
            A.RandomShadow(shadow_roi=(0, 0.5, 1, 1), p=0.2),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'])),
    }
    
    if preset not in presets:
        raise ValueError(f"Unknown preset. Available: {list(presets.keys())}")
    
    return presets[preset]


if __name__ == '__main__':
    # Demo usage
    list_presets()
    print("\nExample - Moderate config:")
    config = get_augmentation_config('moderate')
    for k, v in sorted(config.items()):
        print(f"  {k}: {v}")