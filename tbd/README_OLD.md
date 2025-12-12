# Cotton Weed Detection Package

A streamlined, data-centric AI toolkit for the 3LC Cotton Weed Detection Challenge. This package provides everything needed for the train-fix-retrain workflow with full 3LC integration.

## Design Philosophy

This package emphasizes **simplicity and practicality** over feature bloat:

- **Few presets, many knobs**: Three augmentation presets (`minimal`, `moderate`, `aggressive`) rather than eight. Easy to customize from any preset.
- **Configuration as code**: All settings in dataclasses with sensible defaults and YAML support.
- **3LC-first**: Built for the train-fix-retrain loop with native 3LC integration.
- **No unnecessary wrappers**: Visualization left to 3LC Dashboard and YOLO's built-in tools.

## Project Structure

```
project_root/
├── src/weed_detect/          # Source package
│   ├── __init__.py           # Public API exports
│   ├── config.py             # Configuration dataclasses + presets
│   ├── data.py               # Dataset validation + 3LC tables
│   ├── training.py           # Training pipeline
│   ├── inference.py          # Prediction + confidence optimization
│   ├── tuning.py             # Hyperparameter/augmentation search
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

```bash
# Editable install (recommended for development)
pip install -e .

# Or install dependencies directly
pip install 3lc-ultralytics pandas pyyaml

# For GPU training, ensure CUDA-enabled PyTorch:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Quick Start

### 1. Check Environment

```bash
python -m weed_detect.main check
```

### 2. Train a Model

```bash
# Using defaults
python train.py

# With custom settings
python train.py --run-name v2_experiment --epochs 100 --augmentation aggressive

# After editing labels in Dashboard, specify the edited table URL
python train.py --run-name v3_fixed --train-table-url "path/to/edited/table"
```

### 3. Generate Predictions

```bash
# Auto-find latest weights
python predict.py

# With confidence threshold optimization
python predict.py --optimize-threshold

# Specify weights and threshold
python predict.py --weights runs/v2_experiment/weights/best.pt --conf 0.3
```

### 4. Hyperparameter Search

```bash
# Random search over learning rate and optimizer
python -m weed_detect.main search --type random --params lr0 optimizer --trials 10

# Grid search
python -m weed_detect.main search --type grid --grid lr_sweep --epochs 30

# Augmentation search
python -m weed_detect.main search --type augmentation --trials 8
```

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
from weed_detect import predict_with_optimized_threshold

# Full pipeline: optimize on validation, apply to test
submission_path, best_threshold = predict_with_optimized_threshold()
print(f"Optimal threshold: {best_threshold:.2f}")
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

### Augmentation Presets

| Preset | Purpose | Key Settings |
|--------|---------|--------------|
| `minimal` | Baseline (no aug except flip) | mosaic=0, mixup=0, fliplr=0.5 |
| `moderate` | **Recommended default** | mosaic=1.0, mixup=0.05, scale=0.5 |
| `aggressive` | Maximum regularization | mosaic=1.0, mixup=0.15, copy_paste=0.15 |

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

See `list_search_spaces()` for complete list.

## The Train-Fix-Retrain Loop

This is the core workflow for data-centric AI:

1. **Train** baseline model with 3LC tracking
2. **Analyze** in 3LC Dashboard - find errors, mislabels, missing annotations
3. **Fix** data issues directly in Dashboard
4. **Retrain** with corrected data (tables auto-update with `.latest()`)
5. **Repeat** until performance plateaus

```python
# Initial training
result_v1 = train(cfg)

# >>> Analyze in Dashboard, fix labels <<<

# Retrain with fixes (tables auto-load latest version)
tables_v2 = load_tables(cfg)  # Gets edited tables automatically
cfg.training.run_name = "v2_after_fixes"
result_v2 = train(cfg, tables_v2)

# Compare
print(f"v1: {result_v1.map50:.4f} → v2: {result_v2.map50:.4f}")
```

## Competition Rules (Enforced)

| Rule | Status |
|------|--------|
| YOLOv8n model only | ✓ Enforced in training.py |
| 640 input size | ✓ Fixed, cannot be changed |
| No ensembles | ✓ Single model only |
| No TTA | ✓ Not implemented |
| Hyperparameter tuning | ✓ Allowed and supported |
| Augmentation | ✓ Allowed and supported |
| Confidence threshold tuning | ✓ Allowed and supported |

## Module Reference

| Module | Purpose |
|--------|---------|
| `config.py` | Configuration dataclasses, presets, YAML I/O |
| `data.py` | Dataset validation, 3LC table management |
| `training.py` | Training pipeline, TrainingResult |
| `inference.py` | Prediction, submission CSV, confidence optimization |
| `tuning.py` | Random/grid search, augmentation comparison |
| `utils.py` | Environment checks, run metrics, comparison |
| `main.py` | CLI commands |

## Useful Commands

```bash
# List all training runs
python -m weed_detect.main runs

# Compare specific runs
python -m weed_detect.main runs --compare v1_baseline v2_fixed v3_tuned

# View available search spaces
python -c "from weed_detect import list_search_spaces; list_search_spaces()"
```

## Resources

- **3LC Dashboard**: https://dashboard.3lc.ai
- **3LC Documentation**: https://docs.3lc.ai
- **Competition Page**: https://kaggle.com/competitions/the-3lc-cotton-weed-detection-challenge
- **Discord**: https://discord.gg/T6GS5nWGp8