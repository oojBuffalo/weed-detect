# Usage Guide

Detailed reference for the `weed_detect` package: Python API, CLI, configuration, and
the tuning/ensemble workflows. For a 5-minute introduction see [QUICKSTART.md](QUICKSTART.md).

## Contents

- [Python API](#python-api)
- [Augmentation Presets](#augmentation-presets)
- [Dataset Analysis](#dataset-analysis)
- [Hyperparameter Search](#hyperparameter-search)
- [Confidence Threshold Optimization](#confidence-threshold-optimization)
- [Pseudo-Ensemble](#pseudo-ensemble)
- [Configuration](#configuration)
- [The Train-Fix-Retrain Loop](#the-train-fix-retrain-loop)
- [CLI Reference](#cli-reference)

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

**Why no vertical flip?** Plants grow upward due to gravity. Vertically flipped images
create physically implausible training examples that can confuse the model.

**Why conservative hue shifts?** Green is the dominant and diagnostic color for plants.
Large hue shifts could make healthy plants appear dead/diseased, creating unrealistic examples.

**Why high mosaic probability?** Mosaic augmentation combines 4 training images into 1,
creates scale variation naturally, improves small object detection significantly, and
increases effective batch diversity.

---

## Dataset Analysis

Understanding your data informs training decisions:

```python
from weed_detect import (
    analyze_dataset, print_analysis_report,
    validate_labels, print_validation_report,
    get_recommendations
)

# 1. Comprehensive analysis: class distribution, box sizes, objects per image
stats = analyze_dataset(cfg, splits=['train', 'val'])
print_analysis_report(stats, cfg)

# 2. Validate labels for errors (missing labels, invalid class IDs / coordinates)
issues = validate_labels(cfg, split='train')
print_validation_report(issues)

# 3. Get actionable recommendations
for rec in get_recommendations(stats):
    print(rec)
```

```bash
# CLI equivalents
uv run python -m weed_detect.main analyze
uv run python -m weed_detect.main analyze --validate --split both
```

---

## Hyperparameter Search

### Search Spaces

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

### Running Searches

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

### Suggested Grids and Preset Comparison

```python
from weed_detect import get_suggested_grid, list_search_spaces, compare_augmentation_presets

list_search_spaces()                        # View all available search spaces
grid = get_suggested_grid('lr_sweep')       # Quick LR sweep
grid = get_suggested_grid('optimizer_compare')
grid = get_suggested_grid('core_hparams')
grid = get_suggested_grid('augmentation')

# Compare augmentation presets head-to-head
results = compare_augmentation_presets(tables=tables, epochs_per_preset=30)
print(results.summary())
```

---

## Confidence Threshold Optimization

Finding the optimal confidence threshold is often overlooked but can significantly
impact mAP@0.5.

### Global Threshold

```python
from weed_detect import full_inference_pipeline

submission_path, metadata = full_inference_pipeline(
    optimize_thresholds=True,
    per_class=False,
    optimize_for='f1',
)
print(f"Best threshold: {metadata['global_threshold']:.2f}")
```

### Per-Class Thresholds

Different weed classes may have different optimal thresholds based on visual
distinctiveness and confidence calibration — Carpetweed (small, ground-hugging) often
benefits from a lower threshold than Palmer Amaranth (tall, distinctive):

```python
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

Combines predictions from multiple independently-trained YOLOv8n models using Weighted
Box Fusion (WBF). Each model makes slightly different errors due to random
initialization and training dynamics; averaging predictions reduces variance.

```python
from weed_detect.ensemble import train_ensemble_models, PseudoEnsemble, get_diverse_training_configs

# Train 3 diverse models (varying seed, optimizer, lr, augmentation)
model_paths = train_ensemble_models(
    tables=tables,
    n_models=3,
    epochs=50,
    base_augmentation='moderate',
)

# Fuse predictions and generate a submission
ensemble = PseudoEnsemble(
    model_paths=model_paths,
    model_weights=[1.0, 1.0, 1.0],
)
submission_path = ensemble.predict_and_save(
    image_dir='data/test/images',
    output_csv='ensemble_submission.csv',
    final_conf_threshold=0.25,
)
```

---

## Configuration

All settings live in dataclasses with sensible defaults and YAML support.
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

```python
cfg = Config.from_yaml("configs/config.yaml")
```

---

## The Train-Fix-Retrain Loop

The core workflow for data-centric AI with [3LC](https://3lc.ai):

1. **Train** baseline model with 3LC tracking
2. **Analyze** in 3LC Dashboard — find errors, mislabels, missing annotations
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

print(f"v1: {result_v1.map50:.4f} → v2: {result_v2.map50:.4f}")
```

---

## CLI Reference

```bash
# Check environment and dataset
uv run python -m weed_detect.main check

# Analyze dataset with recommendations
uv run python -m weed_detect.main analyze
uv run python -m weed_detect.main analyze --validate --split both

# Train model
uv run python -m weed_detect.main train
uv run python -m weed_detect.main train --run-name v2 --epochs 100 --augmentation aggressive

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

Top-level convenience scripts:

```bash
uv run python train.py --run-name v2_experiment --epochs 100 --augmentation aggressive
uv run python predict.py --optimize-threshold
uv run python predict.py --weights runs/v2_experiment/weights/best.pt --conf 0.3
```

The full six-stage tuning pipeline (see [../scripts/](../scripts)):

```bash
# Run complete pipeline
uv run python scripts/run_tuning.py --all

# Run a specific stage, or resume from one
uv run python scripts/run_tuning.py --stage 1
uv run python scripts/run_tuning.py --from-stage 3
```

---

## Module Reference

| Module | Purpose |
|--------|---------|
| `config.py` | Configuration dataclasses, 8 augmentation presets, YAML I/O |
| `data.py` | Dataset validation, analysis, recommendations, 3LC table management |
| `training.py` | Training pipeline, `TrainingResult` |
| `inference.py` | Prediction, submission CSV, global & per-class confidence optimization |
| `tuning.py` | Random/grid search, augmentation comparison, search spaces |
| `ensemble.py` | Pseudo-ensemble with Weighted Box Fusion (WBF) |
| `utils.py` | Environment checks, run metrics, comparison utilities |
| `main.py` | CLI commands |
