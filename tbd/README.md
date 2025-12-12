# Cotton Weed Detection - Augmentation & Hyperparameter Tuning Toolkit

This toolkit provides comprehensive support for the data-centric AI workflow in the Cotton Weed Detection Challenge. Since the model architecture is fixed (YOLOv8n), performance improvements must come from **data quality** and **training configuration**.

## Module Overview

| Module | Purpose |
|--------|---------|
| `augmentation_configs.py` | Curated augmentation presets for agricultural imagery |
| `hyperparameter_tuning.py` | Hyperparameter search spaces and optimization strategies |
| `training_utils.py` | Unified training interface combining all configurations |
| `data_analysis.py` | Dataset analysis tools for informed decision-making |
| `confidence_tuning.py` | Post-training inference optimization |

---

## Quick Start

### 1. Basic Training with Presets

```python
from training_utils import train_model

# Load your 3LC tables
tables = {"train": train_table.latest(), "val": val_table.latest()}

# Train with sensible defaults
result = train_model(
    tables=tables,
    run_name='v1_baseline',
    augmentation_preset='moderate',
    hyperparameter_preset='baseline',
    epochs=50
)

print(f"mAP@0.5: {result.mAP50:.4f}")
print(f"Weights: {result.weights_path}")
```

### 2. Analyze Your Dataset First

```python
from data_analysis import analyze_dataset, print_analysis_report

stats = analyze_dataset('./cotton_weed_dataset')
print_analysis_report(stats)

# Get automatic recommendations
from data_analysis import get_recommendations
for rec in get_recommendations(stats):
    print(rec)
```

### 3. Optimize Confidence Threshold

```python
from confidence_tuning import optimize_and_predict
from ultralytics import YOLO

model = YOLO('runs/detect/train/weights/best.pt')

best_thresh = optimize_and_predict(
    model=model,
    val_data_path='val/images',
    test_data_path='test/images',
    output_csv='submission_optimized.csv'
)
```

---

## Augmentation Presets

Each preset is designed for specific scenarios in agricultural object detection:

| Preset | Use Case | Key Settings |
|--------|----------|--------------|
| `minimal` | Baseline (no augmentation except flip) | All disabled, fliplr=0.5 |
| `light` | Initial experiments | degrees=5, scale=0.25, mosaic=0.5 |
| `moderate` | **Recommended default** | degrees=10, scale=0.5, mosaic=1.0 |
| `aggressive` | Small datasets, overfitting | All high, copy_paste=0.1 |
| `small_objects` | Carpetweed focus | scale=0.9, mosaic=1.0, copy_paste=0.15 |
| `class_imbalance` | Unbalanced class distribution | copy_paste=0.3, mixup=0.1 |
| `lighting_robust` | Variable lighting conditions | HSV variations high |
| `fine_tune` | After label corrections | Conservative settings |

### Domain-Specific Considerations

**Why no vertical flip?** Plants grow upward due to gravity. Vertically flipped images create physically implausible training examples that can confuse the model.

**Why conservative hue shifts?** Green is the dominant and diagnostic color for plants. Large hue shifts could make healthy plants appear dead/diseased, creating unrealistic examples.

**Why high mosaic probability?** Mosaic augmentation:
- Combines 4 training images into 1
- Creates scale variation naturally
- Improves small object detection significantly
- Increases effective batch diversity

---

## Hyperparameter Presets

| Preset | Purpose | Key Settings |
|--------|---------|--------------|
| `baseline` | Standard starting point | AdamW, lr=0.01, batch=16 |
| `fast_converge` | Quick experiments | Higher LR, fewer epochs |
| `sgd_classic` | Often better generalization | SGD, momentum=0.95 |
| `low_memory` | GPU memory constrained | batch=8, lower LR |
| `regularized` | Prevent overfitting | weight_decay=0.01, dropout=0.1 |
| `classification_focus` | Class confusion issues | Higher cls loss weight |
| `localization_focus` | Poor box accuracy | Higher box loss weight |

---

## Hyperparameter Search

### Random Search (Recommended for Initial Exploration)

```python
from hyperparameter_tuning import run_random_search

results = run_random_search(
    tables=tables,
    n_trials=10,
    epochs_per_trial=20,
    params_to_search=['lr0', 'optimizer', 'weight_decay', 'batch']
)

print(results.summary())
results.to_json('hp_search_results.json')
```

### Grid Search (For Focused Refinement)

```python
from hyperparameter_tuning import run_grid_search, get_suggested_search

# Use predefined search grid
param_grid = get_suggested_search('lr_sweep')
# or: param_grid = {'lr0': [0.001, 0.01, 0.1], 'batch': [8, 16]}

results = run_grid_search(
    tables=tables,
    param_grids=param_grid,
    epochs_per_trial=30
)
```

---

## Data Analysis Workflow

Understanding your data informs your augmentation and training decisions:

```python
from data_analysis import analyze_dataset, validate_labels, print_analysis_report

# 1. Validate labels for errors
issues = validate_labels('./cotton_weed_dataset', 'train')
if issues['invalid_class']:
    print("Found invalid class IDs!")

# 2. Analyze dataset statistics  
stats = analyze_dataset('./cotton_weed_dataset')
print_analysis_report(stats)

# The report shows:
# - Class distribution (imbalance?)
# - Box sizes (small objects?)
# - Objects per image (density?)
# - Automatic recommendations
```

---

## Integration with 3LC Workflow

These tools integrate seamlessly with the train-fix-retrain loop:

```python
import tlc
from training_utils import train_model, train_after_label_fixes

# Phase 1: Initial training
result_v1 = train_model(
    tables=tables,
    run_name='v1_baseline',
    augmentation_preset='moderate',
    epochs=50
)

# Phase 2: Analyze in 3LC Dashboard, fix labels
# ... (manual work in Dashboard) ...

# Phase 3: Retrain with corrected data
tables_v2 = {
    "train": train_table.latest(),  # Automatically gets edits
    "val": val_table.latest()
}

result_v2 = train_after_label_fixes(
    tables=tables_v2,
    run_name='v2_after_fixes',
    epochs=50,
    description='Fixed Morning Glory mislabels'
)
```

---

## Comparison Workflows

### Compare Augmentation Strategies

```python
from training_utils import compare_augmentations

results = compare_augmentations(
    tables=tables,
    presets=['minimal', 'light', 'moderate', 'aggressive'],
    epochs_per_preset=30
)
# Prints comparison table with mAP for each
```

### Compare Hyperparameter Presets

```python
from training_utils import compare_hyperparameters

results = compare_hyperparameters(
    tables=tables,
    presets=['baseline', 'sgd_classic', 'regularized'],
    epochs_per_preset=30
)
```

---

## Complete Example Workflow

```python
# ============================================================
# COMPLETE TRAINING WORKFLOW
# ============================================================

# Step 1: Analyze dataset
from data_analysis import analyze_dataset, get_recommendations
stats = analyze_dataset('.')
for rec in get_recommendations(stats):
    print(rec)

# Step 2: Load tables
import tlc
train_table = tlc.Table.from_names(
    project_name="cotton_weed_detection",
    dataset_name="cotton_weed",
    table_name="cotton_weed-train1"
).latest()

val_table = tlc.Table.from_names(
    project_name="cotton_weed_detection",
    dataset_name="cotton_weed",
    table_name="cotton_weed-val1"
).latest()

tables = {"train": train_table, "val": val_table}

# Step 3: Train with recommended settings
from training_utils import train_model

result = train_model(
    tables=tables,
    run_name='v1_analyzed',
    augmentation_preset='moderate',  # Or based on recommendations
    hyperparameter_preset='baseline',
    epochs=50
)

# Step 4: Optimize confidence threshold
from confidence_tuning import optimize_and_predict
from ultralytics import YOLO

model = YOLO(result.weights_path)
best_thresh = optimize_and_predict(
    model=model,
    val_data_path='val/images',
    test_data_path='test/images'
)

# Step 5: Submit to Kaggle!
```

---

## Possible Improvements and Future Features

Below is a prioritized list of features, improvements, and adjustments that could enhance workflow or performance for this competition. These are organized by implementation complexity and expected impact.

### High Impact, Low Effort

1. **Learning Rate Scheduling Visualization**
   - Plot LR curves for different schedules (cosine, linear, step)
   - Helps understand warmup behavior and final LR decay

2. **Early Stopping Callbacks**
   - Custom early stopping based on per-class metrics
   - Stop if minority class performance plateaus

3. **Class-Weighted Loss Configuration**
   - Automatic calculation of class weights from distribution
   - Integration with `cls_pw` parameter in YOLO

4. **Augmentation Visualization**
   - Generate sample augmented images for each preset
   - Visual sanity check before training

### High Impact, Medium Effort

5. **Pseudo-Labeling Pipeline**
   - Use confident predictions on unlabeled test set
   - Retrain with pseudo-labels (semi-supervised learning)
   - Careful confidence thresholding required

6. **Cross-Validation Framework**
   - K-fold CV for more robust hyperparameter evaluation
   - Essential for small dataset (542 images)
   - Stratified by class distribution

7. **Ensemble-Free Prediction Aggregation**
   - Train multiple models with different seeds
   - Use best single model (not ensemble, which is prohibited)
   - Track variance across seeds

8. **Hard Example Mining Integration**
   - Automatic identification of high-loss samples
   - Export to 3LC for focused review
   - Weighted sampling for next training iteration

### Medium Impact, Medium Effort

9. **Automated Label Quality Scoring**
   - Confidence-based quality scores for annotations
   - Flag suspicious labels automatically
   - Prioritize review in 3LC Dashboard

10. **Class Confusion Matrix Analysis**
    - Detailed per-class confusion tracking
    - Identify systematic misclassifications
    - Guide targeted data collection

11. **Box Size Stratification**
    - Separate evaluation by object size
    - Identify if small/medium/large objects need different treatment
    - Adjust augmentation accordingly

12. **Training Curriculum**
    - Start with easy examples (large, clear weeds)
    - Gradually introduce harder samples
    - May improve convergence

### Lower Priority, Higher Effort

13. **Active Learning Loop**
    - Uncertainty-based sample selection
    - Prioritize annotation of informative images
    - Useful if collecting more data

14. **Feature Visualization**
    - GradCAM or attention maps
    - Understand what model "sees"
    - Debug unexpected failures

15. **Synthetic Data Generation**
    - Generate synthetic weed images
    - Use copy-paste at scale
    - Requires careful validation

16. **Custom Anchor Optimization**
    - K-means clustering on ground truth boxes
    - May not apply to anchor-free YOLO versions

### Infrastructure Improvements

17. **Experiment Dashboard Integration**
    - Rich comparison views beyond 3LC
    - MLflow or Weights & Biases integration

18. **Distributed Training Support**
    - Multi-GPU training utilities
    - Faster hyperparameter search

19. **Reproducibility Guarantees**
    - Seed management across all random sources
    - Deterministic training mode

20. **Automated Submission Pipeline**
    - Kaggle API integration
    - Automatic submission after training completes

---

## Files in This Toolkit

```
├── augmentation_configs.py     # Augmentation presets and configuration
├── hyperparameter_tuning.py    # HP search spaces and strategies
├── training_utils.py           # Unified training interface
├── data_analysis.py            # Dataset analysis tools
├── confidence_tuning.py        # Inference threshold optimization
└── README.md                   # This documentation
```

---

## Competition Rules Compliance

All utilities in this toolkit comply with competition rules:

✅ **YOLOv8n only** - All training uses yolov8n.pt  
✅ **640 input size** - Fixed in all configurations  
✅ **No ensembles** - Single model training only  
✅ **No TTA** - Test-time augmentation disabled  
✅ **Allowed**: Hyperparameter tuning, augmentation, confidence thresholds  

---

## Support

- **3LC Discord**: https://discord.gg/T6GS5nWGp8
- **3LC Documentation**: https://docs.3lc.ai/
- **Competition Discussion**: Kaggle forums