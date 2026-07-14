# Quickstart Guide

Get up and running with the Cotton Weed Detection package in 5 minutes.

## 1. Install

```bash
# Install uv (if needed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Sync and install
uv sync
```

## 2. Check Your Setup

```bash
uv run python -m weed_detect.main check
```

This verifies your environment, GPU, and dataset structure.

## 3. Analyze Your Data

```bash
uv run python -m weed_detect.main analyze --validate
```

Review the recommendations—they'll guide your augmentation choice.

## 4. Train Your First Model

```bash
# Baseline with recommended settings
uv run python -m weed_detect.main train --run-name v1_baseline --epochs 50 --augmentation moderate
```

**Augmentation presets:**
| Preset | When to use |
|--------|-------------|
| `minimal` | Establish baseline (no augmentation) |
| `moderate` | Default starting point |
| `aggressive` | Overfitting or small dataset |
| `small_objects` | Many small weeds (Carpetweed) |
| `class_imbalance` | Uneven class distribution |

## 5. Generate Submission

```bash
# With automatic threshold optimization
uv run python -m weed_detect.main predict --optimize-threshold

# Or with per-class thresholds (often better)
uv run python -m weed_detect.main predict --per-class --optimize-for f1
```

## 6. Improve with 3LC Dashboard

1. Open [3LC Dashboard](https://dashboard.3lc.ai)
2. Review predictions on training data
3. Fix mislabeled/missing annotations
4. Retrain:

```bash
uv run python -m weed_detect.main train --run-name v2_fixed --augmentation fine_tune --epochs 50
```

---

## Python API (Quick Version)

```python
from weed_detect import (
    Config, train, load_tables, register_tables,
    AugmentationConfig, full_inference_pipeline
)

# Setup
cfg = Config()
cfg.training.run_name = "my_run"
cfg.training.epochs = 50
cfg.augmentation = AugmentationConfig.moderate()

# First time only
register_tables(cfg)

# Train
tables = load_tables(cfg)
result = train(cfg, tables)
print(f"mAP@0.5: {result.map50:.4f}")

# Predict with optimized thresholds
submission, metadata = full_inference_pipeline(
    cfg=cfg,
    optimize_thresholds=True,
    per_class=True,
)
```

---

## Common Workflows

### After Fixing Labels in Dashboard

```bash
uv run python -m weed_detect.main train \
    --run-name v2_after_fixes \
    --augmentation fine_tune \
    --epochs 50
```

### Hyperparameter Search

```bash
# Quick learning rate sweep
uv run python -m weed_detect.main search --type grid --grid lr_sweep --epochs 20

# Random search over multiple params
uv run python -m weed_detect.main search --type random --params lr0 optimizer weight_decay --trials 10
```

### Compare Your Runs

```bash
uv run python -m weed_detect.main runs --compare v1_baseline v2_fixed
```

---

## Tips

1. **Always analyze first** — dataset recommendations save time
2. **Start with `moderate` augmentation** — adjust based on results
3. **Optimize thresholds** — easy 1-2% mAP boost
4. **Use `fine_tune` preset** after label corrections
5. **Check 3LC Dashboard** — visual inspection catches issues metrics miss

---

## Next Steps

- Read the [usage guide](USAGE.md) for the full Python API and CLI reference
- Explore pseudo-ensembles for final submissions
- Try per-class threshold optimization

