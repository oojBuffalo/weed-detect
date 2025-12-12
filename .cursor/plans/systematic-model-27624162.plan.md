---
name: Systematic Tuning and Pseudo-Ensemble Creation
overview: ""
todos:
  - id: 6261d7f7-0ff3-42a6-854b-e2066cd1ba30
    content: Run augmentation preset comparison (minimal/moderate/aggressive)
    status: pending
  - id: 4d5315fe-2fb5-4a51-8e60-890b9499b8ae
    content: Run hyperparameter search (LR, optimizer, loss weights)
    status: pending
  - id: 8cedefd0-b38f-46aa-a0a6-444ccfab63e2
    content: Fine-tune augmentation parameters with best hyperparams
    status: pending
  - id: c992da88-5109-49f4-85e0-9e4f51740a82
    content: Train 3 diverse models for pseudo-ensemble
    status: pending
  - id: 002bf5ac-0869-4cbf-9363-ccb27ac1a4d2
    content: Optimize confidence thresholds (global + per-class)
    status: pending
  - id: c85f0318-7d3f-4347-bc5f-9660e686497e
    content: Generate final ensemble submission
    status: pending
---

# Systematic Tuning and Pseudo-Ensemble Creation

## Key Insight: Interaction Between Tuning Stages

Augmentation and hyperparameters interact strongly. We'll use a **staged approach** that accounts for this:

```
Stage 1: Augmentation Preset Comparison (3 runs)
    ↓ Pick best preset
Stage 2: Hyperparameter Search (~8-12 runs)
    ↓ Pick best config
Stage 3: Fine-tune Augmentation (~6 runs)
    ↓ Finalize augmentation
Stage 4: Train 3 Diverse Models for Ensemble (3 runs)
    ↓ 
Stage 5: Confidence Threshold Optimization (no training)
    ↓
Stage 6: Generate Final Submission
```

**Total estimate: ~20-24 training runs** (shorter epochs for search, full epochs for final models)

---

## Stage 1: Augmentation Preset Comparison

Quickly determine which augmentation level works best for your curated dataset.

**File:** [src/weed_detect/tuning.py](src/weed_detect/tuning.py)

```python
from weed_detect.tuning import compare_augmentation_presets
from weed_detect.data import load_tables
from weed_detect.config import default_config

tables = load_tables(default_config)
results = compare_augmentation_presets(tables, epochs_per_preset=25)
print(results.summary())
```

**Runs:** 3 (minimal, moderate, aggressive)

**Output:** Best augmentation preset to use as baseline

---

## Stage 2: Hyperparameter Search

Search core hyperparameters using the winning augmentation preset.

```python
from weed_detect.tuning import random_search, grid_search, SUGGESTED_GRIDS

# Option A: Focused LR sweep (5 runs)
results = grid_search(
    tables=tables,
    param_grid={'lr0': [0.001, 0.005, 0.01, 0.02, 0.05]},
    epochs_per_trial=25,
    base_config={'mosaic': 1.0, 'mixup': 0.05},  # From Stage 1
)

# Option B: Broader random search (10 runs)
results = random_search(
    tables=tables,
    params=['lr0', 'optimizer', 'weight_decay', 'box', 'cls'],
    n_trials=10,
    epochs_per_trial=20,
)
```

**Runs:** 5-10

**Output:** Optimal learning rate, optimizer, loss weights

---

## Stage 3: Fine-tune Augmentation

With optimal hyperparameters locked, refine augmentation parameters.

```python
from weed_detect.tuning import search_augmentation

# Random search over augmentation space
results = search_augmentation(
    tables=tables,
    n_trials=6,
    epochs_per_trial=25,
    cfg=cfg,  # With best hyperparams from Stage 2
)
```

**Runs:** 6

**Output:** Final augmentation configuration

---

## Stage 4: Train 3 Diverse Models for Ensemble

Train final models with **intentional diversity**:

| Model | Variation | Purpose |

|-------|-----------|---------|

| Model A | Best config, seed 42 | Primary model |

| Model B | +10% LR, more augmentation, seed 123 | Captures different patterns |

| Model C | -10% LR, less augmentation, seed 456 | Conservative complement |

```python
from weed_detect.training import train
from weed_detect.config import Config, AugmentationConfig

# Model A: Best config
cfg_a = Config()
cfg_a.training.run_name = "ensemble_model_a"
cfg_a.training.lr0 = BEST_LR
cfg_a.training.epochs = 50
# ... apply best settings
result_a = train(cfg_a, tables)

# Model B: Higher LR + more augmentation
cfg_b = Config()
cfg_b.training.run_name = "ensemble_model_b"
cfg_b.training.lr0 = BEST_LR * 1.1
cfg_b.augmentation = AugmentationConfig.aggressive()
result_b = train(cfg_b, tables)

# Model C: Lower LR + moderate augmentation
cfg_c = Config()
cfg_c.training.run_name = "ensemble_model_c"
cfg_c.training.lr0 = BEST_LR * 0.9
cfg_c.augmentation = AugmentationConfig.moderate()
result_c = train(cfg_c, tables)
```

**Runs:** 3 (full epochs, ~50 each)

---

## Stage 5: Confidence Threshold Optimization

After training, find optimal thresholds for each model and the ensemble.

**File:** [src/weed_detect/inference.py](src/weed_detect/inference.py)

```python
from weed_detect.inference import optimize_confidence_threshold, find_per_class_thresholds
from ultralytics import YOLO

model = YOLO('runs/detect/ensemble_model_a/weights/best.pt')

# Global threshold optimization
best_thresh, metrics = optimize_confidence_threshold(
    model=model,
    val_images_path='data/val/images',
    val_labels_path='data/val/labels',
    optimize_for='f1',  # or 'map50'
)

# Per-class thresholds (often improves by 1-2%)
per_class_thresh, per_class_metrics = find_per_class_thresholds(
    model=model,
    val_images_path='data/val/images',
    val_labels_path='data/val/labels',
)
```

**Runs:** 0 (inference only)

---

## Stage 6: Create Pseudo-Ensemble and Generate Submission

Combine models using Weighted Box Fusion.

**File:** [src/weed_detect/ensemble.py](src/weed_detect/ensemble.py)

```python
from weed_detect.ensemble import PseudoEnsemble

ensemble = PseudoEnsemble([
    'runs/detect/ensemble_model_a/weights/best.pt',
    'runs/detect/ensemble_model_b/weights/best.pt',
    'runs/detect/ensemble_model_c/weights/best.pt',
])

# Generate submission with ensemble
ensemble.predict_and_save(
    'data/test/images',
    'outputs/submissions/submission_ensemble.csv',
    conf_threshold=0.15,  # Low for WBF, tune this
    final_conf_threshold=best_thresh,  # From Stage 5
)
```

---

## Implementation Notes

1. **Track all experiments in 3LC Dashboard** - results automatically logged
2. **Save search results to JSON** for reproducibility:
   ```python
   results.to_json('outputs/search_results/stage1_augmentation.json')
   ```

3. **Consider shorter epochs for search stages** (20-25) and full epochs (50+) for final models
4. **The `SEARCH_SPACES` dict in tuning.py defines all searchable parameters**

---

## Files to Modify/Create

| File | Purpose |

|------|---------|

| `scripts/run_tuning.py` | New script orchestrating all stages |

| `configs/ensemble_configs/` | Directory for final model configs |