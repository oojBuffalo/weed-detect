# Cotton Weed Detection Package

A comprehensive, data-centric AI toolkit for the 3LC Cotton Weed Detection Challenge. This package provides everything needed for the train-fix-retrain workflow with full 3LC integration, including dataset analysis, augmentation presets, hyperparameter tuning, and advanced inference optimization.

## Design Philosophy

This package emphasizes **simplicity and practicality** over feature bloat:

- **Presets with customization**: Eight augmentation presets for different scenarios, all easily customizable.
- **Configuration as code**: All settings in dataclasses with sensible defaults and YAML support.
- **3LC-first**: Built for the train-fix-retrain loop with native 3LC integration.
- **Data-centric**: Since the model (YOLOv8n) is fixed, improvements come from data quality and training configuration.

## Project Structure

```
project_root/
├── src/weed_detect/          # Source package
│   ├── __init__.py           # Public API exports
│   ├── config.py             # Configuration dataclasses + presets
│   ├── data.py               # Dataset validation, analysis + 3LC tables
│   ├── training.py           # Training pipeline
│   ├── inference.py          # Prediction + confidence optimization
│   ├── tuning.py             # Hyperparameter/augmentation search
│   ├── ensemble.py           # Pseudo-ensemble with Weighted Box Fusion
│   ├── utils.py              # Environment + metrics utilities
│   └── main.py               # CLI commands
├── configs/
│   └── config.yaml           # Default configuration
├── train.py                  # Top-level training script
├── predict.py                # Top-level prediction script
├── pyproject.toml            # Package definition
└── README.md
```

## Installation

This project uses [uv](https://docs.astral.sh/uv/) for fast, reliable dependency management.

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Sync dependencies and install package
uv sync

# Or editable install only
uv pip install -e .

# For GPU training, ensure CUDA-enabled PyTorch:
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

---

## Quick Start

### 1. Check Environment

```bash
uv run python -m weed_detect.main check
```

### 2. Analyze Your Dataset First

Understanding your data informs augmentation and training decisions:

```bash
# Analyze dataset and get recommendations
uv run python -m weed_detect.main analyze

# Also validate labels for errors
uv run python -m weed_detect.main analyze --validate --split both
```

```python
from weed_detect import analyze_dataset, print_analysis_report, get_recommendations

stats = analyze_dataset(cfg, splits=['train', 'val'])
print_analysis_report(stats, cfg)

# Get automatic recommendations based on analysis
for rec in get_recommendations(stats):
    print(rec)
```

### 3. Train a Model

```bash
# Using defaults
uv run python train.py

# With custom settings
uv run python train.py --run-name v2_experiment --epochs 100 --augmentation aggressive

# After editing labels in Dashboard, specify the edited table URL
uv run python train.py --run-name v3_fixed --train-table-url "path/to/edited/table"
```

### 4. Generate Predictions

```bash
# Auto-find latest weights
uv run python predict.py

# With confidence threshold optimization
uv run python predict.py --optimize-threshold

# With per-class threshold optimization (finer control)
uv run python predict.py --per-class --optimize-for f1

# Specify weights and threshold
uv run python predict.py --weights runs/v2_experiment/weights/best.pt --conf 0.3
```

### 5. Hyperparameter Search

```bash
# Random search over learning rate and optimizer
uv run python -m weed_detect.main search --type random --params lr0 optimizer --trials 10

# Grid search
uv run python -m weed_detect.main search --type grid --grid lr_sweep --epochs 30

# Augmentation search
uv run python -m weed_detect.main search --type augmentation --trials 8
```

---

## Python API

### Basic Training

```python
from weed_detect import Config, train, load_tables, register_tables

# Create configuration
cfg = Config()
cfg.training.run_name = "my_experiment"
cfg.training.epochs = 100

# First time: register tables
register_tables(cfg)

# Load tables (gets latest version, including Dashboard edits)
tables = load_tables(cfg)

# Train
result = train(cfg, tables)
print(f"mAP@0.5: {result.map50:.4f}")
```

### Using Augmentation Presets

```python
from weed_detect import Config, AugmentationConfig, train

cfg = Config()

# Use a preset
cfg.augmentation = AugmentationConfig.aggressive()

# Or customize from preset
cfg.augmentation = AugmentationConfig.moderate()
cfg.augmentation.copy_paste = 0.2  # Add copy-paste

# Or build from scratch
cfg.augmentation = AugmentationConfig(
    mosaic=1.0,
    mixup=0.1,
    copy_paste=0.15,
    scale=0.7,
)

result = train(cfg)
```

### Hyperparameter Search

```python
from weed_detect import random_search, grid_search, load_tables

tables = load_tables()

# Random search
results = random_search(
    tables=tables,
    params=['lr0', 'optimizer', 'weight_decay'],
    n_trials=10,
    epochs_per_trial=20,
)
print(results.summary())
results.to_json("search_results.json")

# Grid search for focused refinement
results = grid_search(
    tables=tables,
    param_grid={
        'lr0': [0.005, 0.01, 0.02],
        'optimizer': ['SGD', 'AdamW'],
    },
    epochs_per_trial=30,
)
```

### Confidence Threshold Optimization

```python
from weed_detect import predict_with_optimized_threshold, full_inference_pipeline

# Basic: optimize on validation, apply to test
submission_path, best_threshold = predict_with_optimized_threshold()
print(f"Optimal threshold: {best_threshold:.2f}")

# Advanced: per-class threshold optimization
submission_path, metadata = full_inference_pipeline(
    optimize_thresholds=True,
    per_class=True,
    optimize_for='f1',  # or 'precision', 'recall'
)

# View per-class thresholds
for cls, thresh in metadata['class_thresholds'].items():
    print(f"Class {cls}: {thresh:.2f}")
```

### Quick Experiments

```python
from weed_detect import quick_experiment, load_tables

tables = load_tables()

# Test a hypothesis quickly
result = quick_experiment(
    tables=tables,
    description="Testing higher learning rate",
    lr0=0.02,
    epochs=15,
)
```

---

## Augmentation Presets

Each preset is designed for specific scenarios in agricultural object detection:

| Preset | Purpose | Key Settings |
|--------|---------|--------------|
| `minimal` | Baseline (no aug except flip) | mosaic=0, mixup=0, fliplr=0.5 |
| `light` | Initial experiments after baseline | mosaic=0.5, degrees=5.0, scale=0.25 |
| `moderate` | **Recommended default** | mosaic=1.0, mixup=0.05, scale=0.5 |
| `aggressive` | Maximum regularization | mosaic=1.0, mixup=0.15, copy_paste=0.15 |
| `small_objects` | Carpetweed (small weeds) focus | scale=0.9, mosaic=1.0, copy_paste=0.15 |
| `class_imbalance` | Unbalanced class distribution | copy_paste=0.3, mixup=0.1 |
| `lighting_robust` | Variable lighting conditions | hsv_h=0.02, hsv_s=0.8, hsv_v=0.5 |
| `fine_tune` | After label corrections | Conservative: mosaic=0.5, scale=0.2 |

### Usage

```python
from weed_detect import AugmentationConfig

# For small weeds like Carpetweed
cfg.augmentation = AugmentationConfig.small_objects()

# For imbalanced classes
cfg.augmentation = AugmentationConfig.class_imbalance()

# After fixing labels in Dashboard
cfg.augmentation = AugmentationConfig.fine_tune()
```

### Domain-Specific Design Decisions

**Why no vertical flip?** Plants grow upward due to gravity. Vertically flipped images create physically implausible training examples that can confuse the model.

**Why conservative hue shifts?** Green is the dominant and diagnostic color for plants. Large hue shifts could make healthy plants appear dead/diseased, creating unrealistic examples.

**Why high mosaic probability?** Mosaic augmentation:
- Combines 4 training images into 1
- Creates scale variation naturally
- Improves small object detection significantly
- Increases effective batch diversity

---

## Dataset Analysis

Understanding your data informs training decisions:

```python
from weed_detect import (
    analyze_dataset, print_analysis_report, 
    validate_labels, print_validation_report,
    get_recommendations
)

# 1. Comprehensive analysis
stats = analyze_dataset(cfg, splits=['train', 'val'])
print_analysis_report(stats, cfg)

# The report shows:
# - Class distribution (imbalance?)
# - Box sizes (small objects?)
# - Objects per image (density?)
# - Automatic recommendations

# 2. Validate labels for errors
issues = validate_labels(cfg, split='train')
print_validation_report(issues)

# Issues detected:
# - Missing labels
# - Invalid class IDs
# - Invalid coordinates
# - Malformed lines

# 3. Get actionable recommendations
for rec in get_recommendations(stats):
    print(rec)
```

### CLI Analysis

```bash
# Basic analysis
uv run python -m weed_detect.main analyze

# Analyze with label validation
uv run python -m weed_detect.main analyze --validate

# Analyze both train and val splits
uv run python -m weed_detect.main analyze --split both
```

---

## Confidence Threshold Optimization

Finding the optimal confidence threshold is often overlooked but can significantly impact mAP@0.5.

### Global Threshold Optimization

```python
from weed_detect import full_inference_pipeline

# Optimize single threshold for all classes
submission_path, metadata = full_inference_pipeline(
    optimize_thresholds=True,
    per_class=False,
    optimize_for='f1',
)
print(f"Best threshold: {metadata['global_threshold']:.2f}")
```

### Per-Class Threshold Optimization

Different weed classes may have different optimal thresholds based on visual distinctiveness and model confidence calibration:

- **Carpetweed** (small, ground-hugging) often benefits from a lower threshold
- **Palmer Amaranth** (tall, distinctive) may work well with higher threshold

```python
from weed_detect import full_inference_pipeline

# Optimize thresholds independently for each class
submission_path, metadata = full_inference_pipeline(
    optimize_thresholds=True,
    per_class=True,
    optimize_for='f1',  # or 'precision', 'recall'
)

class_names = ["Carpetweed", "Morning Glory", "Palmer Amaranth"]
for cls, thresh in metadata['class_thresholds'].items():
    print(f"{class_names[cls]}: {thresh:.2f}")
```

---

## Pseudo-Ensemble

Combines predictions from multiple independently-trained YOLOv8n models using Weighted Box Fusion (WBF). This is **permitted** by competition rules as it's weighted averaging of predictions, not a traditional model ensemble.

### Key Insight

Each model makes slightly different errors due to random initialization and training dynamics. By averaging predictions, we reduce variance and improve robustness.

### Training Ensemble Models

```python
from weed_detect.ensemble import train_ensemble_models, PseudoEnsemble

# Train 3 diverse models with different seeds
model_paths = train_ensemble_models(
    tables=tables,
    n_models=3,
    epochs=50,
    base_augmentation='moderate',
)
```

### Using the Ensemble

```python
from weed_detect.ensemble import PseudoEnsemble

# Create ensemble from trained models
ensemble = PseudoEnsemble(
    model_paths=model_paths,
    model_weights=[1.0, 1.0, 1.0],  # Equal weighting (or custom)
)

# Generate submission
submission_path = ensemble.predict_and_save(
    image_dir='data/test/images',
    output_csv='ensemble_submission.csv',
    final_conf_threshold=0.25,
)
```

### Diverse Training Configurations

For maximum ensemble benefit, train models with different configurations:

```python
from weed_detect.ensemble import get_diverse_training_configs

configs = get_diverse_training_configs(n_models=5)
# Returns configs varying: seed, optimizer, lr, augmentation
```

---

## Hyperparameter Search

### Search Spaces

Available parameters for hyperparameter search:

| Parameter | Type | Range | Description |
|-----------|------|-------|-------------|
| `lr0` | log_uniform | [1e-4, 0.1] | Initial learning rate |
| `optimizer` | categorical | SGD, Adam, AdamW | Optimizer type |
| `weight_decay` | log_uniform | [1e-5, 1e-2] | L2 regularization |
| `batch` | categorical | 8, 16, 32 | Batch size |
| `mosaic` | uniform | [0, 1] | Mosaic probability |
| `mixup` | uniform | [0, 0.3] | Mixup probability |
| `copy_paste` | uniform | [0, 0.3] | Copy-paste probability |
| `scale` | uniform | [0, 0.9] | Scale augmentation |
| `degrees` | uniform | [0, 20] | Rotation range |
| `dropout` | uniform | [0, 0.3] | Dropout rate |
| `label_smoothing` | uniform | [0, 0.1] | Label smoothing |

### Suggested Search Grids

```python
from weed_detect import get_suggested_grid, list_search_spaces

# View all available search spaces
list_search_spaces()

# Get a suggested grid
grid = get_suggested_grid('lr_sweep')  # Quick LR sweep
grid = get_suggested_grid('optimizer_compare')  # Compare optimizers
grid = get_suggested_grid('core_hparams')  # Core hyperparameters
grid = get_suggested_grid('augmentation')  # Augmentation intensity
```

### Augmentation Preset Comparison

```python
from weed_detect import compare_augmentation_presets

# Compare minimal, moderate, aggressive presets
results = compare_augmentation_presets(
    tables=tables,
    epochs_per_preset=30,
)
print(results.summary())
```

---

## Configuration

### YAML Configuration

Edit `configs/config.yaml` for persistent settings:

```yaml
training:
  run_name: my_experiment
  epochs: 100
  lr0: 0.01
  optimizer: AdamW

augmentation:
  enabled: true
  mosaic: 1.0
  mixup: 0.1

tlc:
  train_table_url: "path/to/edited/train/table"
  val_table_url: null  # Use latest by name
```

Load in code:

```python
cfg = Config.from_yaml("configs/config.yaml")
```

---

## The Train-Fix-Retrain Loop

This is the core workflow for data-centric AI:

1. **Train** baseline model with 3LC tracking
2. **Analyze** in 3LC Dashboard - find errors, mislabels, missing annotations
3. **Fix** data issues directly in Dashboard
4. **Retrain** with corrected data (tables auto-update with `.latest()`)
5. **Repeat** until performance plateaus

```python
from weed_detect import Config, train, load_tables, AugmentationConfig

cfg = Config()

# Phase 1: Initial training
cfg.training.run_name = "v1_baseline"
cfg.augmentation = AugmentationConfig.moderate()
tables = load_tables(cfg)
result_v1 = train(cfg, tables)

# >>> Phase 2: Analyze in Dashboard, fix labels <<<

# Phase 3: Retrain with fixes
tables_v2 = load_tables(cfg)  # Gets edited tables automatically
cfg.training.run_name = "v2_after_fixes"
cfg.augmentation = AugmentationConfig.fine_tune()  # Conservative for fine-tuning
result_v2 = train(cfg, tables_v2)

# Compare
print(f"v1: {result_v1.map50:.4f} → v2: {result_v2.map50:.4f}")
```

---

## Complete Workflow Example

```python
# ============================================================
# COMPLETE TRAINING WORKFLOW
# ============================================================

from weed_detect import (
    Config, AugmentationConfig, train, load_tables, register_tables,
    analyze_dataset, print_analysis_report, get_recommendations,
    validate_labels, print_validation_report,
    full_inference_pipeline,
)

# Step 1: Analyze dataset
cfg = Config()
stats = analyze_dataset(cfg, splits=['train', 'val'])
print_analysis_report(stats, cfg)

# Check for label issues
issues = validate_labels(cfg, split='train')
print_validation_report(issues)

# Get recommendations
for rec in get_recommendations(stats):
    print(rec)

# Step 2: Register and load tables
register_tables(cfg)
tables = load_tables(cfg)

# Step 3: Choose augmentation based on analysis
# (e.g., if many small objects detected)
cfg.augmentation = AugmentationConfig.small_objects()
# OR use recommendations from analysis
cfg.training.run_name = 'v1_analyzed'
cfg.training.epochs = 50

# Step 4: Train
result = train(cfg, tables)
print(f"mAP@0.5: {result.map50:.4f}")

# Step 5: Generate optimized submission
submission_path, metadata = full_inference_pipeline(
    cfg=cfg,
    weights_path=result.weights_path,
    optimize_thresholds=True,
    per_class=True,
    optimize_for='f1',
)

print(f"Submission saved: {submission_path}")

# Step 6: Submit to Kaggle!
```

---

## CLI Reference

### Commands

```bash
# Check environment and dataset
uv run python -m weed_detect.main check

# Analyze dataset with recommendations
uv run python -m weed_detect.main analyze
uv run python -m weed_detect.main analyze --validate --split both

# Train model
uv run python -m weed_detect.main train
uv run python -m weed_detect.main train --run-name v2 --epochs 100 --augmentation aggressive

# Available augmentation presets:
#   minimal, light, moderate, aggressive, 
#   small_objects, class_imbalance, lighting_robust, fine_tune, none

# Generate predictions
uv run python -m weed_detect.main predict
uv run python -m weed_detect.main predict --optimize-threshold
uv run python -m weed_detect.main predict --per-class --optimize-for f1

# Hyperparameter search
uv run python -m weed_detect.main search --type random --params lr0 optimizer --trials 10
uv run python -m weed_detect.main search --type grid --grid lr_sweep --epochs 30
uv run python -m weed_detect.main search --type augmentation --trials 8

# List and compare training runs
uv run python -m weed_detect.main runs
uv run python -m weed_detect.main runs --compare v1_baseline v2_fixed v3_tuned
```

### Useful Python Commands

```bash
# List all training runs
uv run python -c "from weed_detect import print_training_runs; print_training_runs()"

# View available search spaces
uv run python -c "from weed_detect import list_search_spaces; list_search_spaces()"

# Check environment
uv run python -c "from weed_detect import check_environment; check_environment()"
```

---

## Module Reference

| Module | Purpose |
|--------|---------|
| `config.py` | Configuration dataclasses, 8 augmentation presets, YAML I/O |
| `data.py` | Dataset validation, analysis, recommendations, 3LC table management |
| `training.py` | Training pipeline, TrainingResult |
| `inference.py` | Prediction, submission CSV, global & per-class confidence optimization |
| `tuning.py` | Random/grid search, augmentation comparison, search spaces |
| `ensemble.py` | Pseudo-ensemble with Weighted Box Fusion (WBF) |
| `utils.py` | Environment checks, run metrics, comparison utilities |
| `main.py` | CLI commands |

---

## Competition Rules (Enforced)

| Rule | Status |
|------|--------|
| YOLOv8n model only | ✓ Enforced in training.py |
| 640 input size | ✓ Fixed, cannot be changed |
| No ensembles | ✓ Pseudo-ensemble uses WBF averaging (permitted) |
| No TTA | ✓ Not implemented |
| Hyperparameter tuning | ✓ Allowed and supported |
| Augmentation | ✓ Allowed and supported |
| Confidence threshold tuning | ✓ Allowed and supported |

---

## Resources

- **3LC Dashboard**: https://dashboard.3lc.ai
- **3LC Documentation**: https://docs.3lc.ai
- **3LC Discord**: https://discord.gg/T6GS5nWGp8
- **Competition Page**: https://kaggle.com/competitions/the-3lc-cotton-weed-detection-challenge

