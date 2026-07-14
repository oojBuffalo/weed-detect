# Cotton Weed Detection 🌾

**Data-centric object detection under hard edge constraints** — a YOLOv8n pipeline built
for the [3LC Cotton Weed Detection Challenge](https://kaggle.com/competitions/the-3lc-cotton-weed-detection-challenge)
(Kaggle), where the model architecture is locked and all gains must come from data
quality, augmentation, and training strategy.

![Python](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11-blue)
![Model](https://img.shields.io/badge/model-YOLOv8n%20%40%20640-orange)
![License](https://img.shields.io/badge/license-MIT-green)

<p align="center">
  <img src="runs/pretrain/cottonweed12/val_batch0_pred.jpg" alt="Validation predictions from the CottonWeedDet12 pretraining run" width="640"><br>
  <em>Validation-batch predictions from the CottonWeedDet12 backbone-pretraining run.</em>
</p>

## The Problem

Detect and classify three weed species in cotton field imagery — **Carpetweed**,
**Morning Glory**, and **Palmer Amaranth** — under rules that mirror agricultural edge
deployment:

| Constraint | Rule |
|---|---|
| Architecture | YOLOv8n **only** (no larger variants, no other architectures) |
| Input size | 640, fixed |
| Ensembles / stacking / TTA | Prohibited (weighted prediction fusion permitted) |
| Labels | Intentionally imperfect — mislabels, missed boxes, inconsistent annotations |

Since the model can't grow, the leverage points are the **data** (fixing labels via the
[3LC](https://3lc.ai) train-fix-retrain loop), the **training recipe** (augmentation +
hyperparameters), and **inference** (confidence calibration, prediction fusion).

## Results

Systematic six-stage tuning on the 542-train / 133-val / 170-test competition dataset.
All metrics are **validation mAP@0.5** (YOLO evaluation):

| Stage | Experiment | Best result |
|---|---|---|
| 1 | Augmentation preset comparison (6 presets × 50 epochs) | **0.839** (`aggressive`) vs 0.746 no-aug baseline |
| 2 | LR sweep + random hyperparameter search | lr₀ = 0.001, Adam → 0.813 |
| 3 | Augmentation fine-tuning around best hyperparameters | 0.805 (no gain over preset — kept Stage 1 recipe) |
| 4 | Three diverse models for prediction fusion | 0.821 / 0.813 / 0.803 |
| 5 | Global + per-class confidence threshold optimization | Fused threshold 0.32; per-class thresholds per model |
| 6 | Weighted Box Fusion of the three models | Final competition submission |

Supporting experiments:

- **Domain-adapted pretraining** — YOLOv8n trained 100 epochs on the public 12-class
  [CottonWeedDet12](https://www.kaggle.com/datasets/yuzhenlu/cottonweeddet12) dataset
  reached **0.940 mAP@0.5**, explored as a cotton-field-specific initialization
  (see [`runs/pretrain/cottonweed12/`](runs/pretrain/cottonweed12)).
- **Auto-label auditing** — Grounding DINO (via autodistill) generated an independent
  label set for all 542 training images
  ([`data/train/labels_autodistill_grounding_dino/`](data/train/labels_autodistill_grounding_dino))
  to cross-check the intentionally-noisy competition labels.
- **Interactive label repair** — 3LC Dashboard integration for per-sample error
  analysis and in-place label edits, with training tables that auto-refresh to the
  latest revision.

Every experiment in the tables above is reproducible from the artifacts in this repo:
run configs and metric curves in [`runs/`](runs), stage-by-stage search results in
[`outputs/search_results/`](outputs/search_results), and final submissions in
[`outputs/submissions/`](outputs/submissions).

## The Pipeline

```mermaid
flowchart LR
    S1["Stage 1<br>Augmentation<br>preset comparison"] --> S2["Stage 2<br>LR sweep +<br>random search"]
    S2 --> S3["Stage 3<br>Augmentation<br>fine-tuning"]
    S3 --> S4["Stage 4<br>Train 3<br>diverse models"]
    S4 --> S5["Stage 5<br>Confidence threshold<br>optimization"]
    S5 --> S6["Stage 6<br>Weighted Box Fusion<br>submission"]
```

Each stage is a standalone script in [`scripts/`](scripts), orchestrated by
`run_tuning.py` with per-stage JSON checkpointing so the pipeline can resume from any
point:

```bash
uv run python scripts/run_tuning.py --all          # full pipeline
uv run python scripts/run_tuning.py --stage 1      # single stage
uv run python scripts/run_tuning.py --from-stage 3 # resume
```

## Repository Structure

```
weed-detect/
├── src/weed_detect/       # Installable package
│   ├── config.py          #   Dataclass configs + 8 augmentation presets + YAML I/O
│   ├── data.py            #   Dataset analysis, label validation, 3LC table management
│   ├── training.py        #   Training pipeline (YOLOv8n + 3LC tracking)
│   ├── tuning.py          #   Random/grid search, preset comparison
│   ├── inference.py       #   Submission generation, threshold optimization
│   ├── ensemble.py        #   Weighted Box Fusion pseudo-ensemble
│   └── main.py            #   CLI (check / analyze / train / predict / search / runs)
├── scripts/               # Six-stage tuning pipeline + orchestrator
├── configs/               # Default YAML config + ensemble configs
├── data/                  # Competition dataset (Git LFS) + external datasets + auto-labels
├── runs/                  # Training run artifacts: args, metric curves, weights (LFS)
├── outputs/               # Search-result JSONs + submission CSVs
├── docs/                  # Quickstart, usage guide, competition brief
├── train.py / predict.py  # Top-level entry points
└── pyproject.toml
```

## Quick Start

Requires Python 3.9–3.11 and [uv](https://docs.astral.sh/uv/). Model weights, images,
and dataset archives are stored with [Git LFS](https://git-lfs.com) — install it and run
`git lfs pull` after cloning.

```bash
git clone https://github.com/oojBuffalo/weed-detect.git
cd weed-detect && git lfs pull

uv sync                                        # install dependencies
uv run python -m weed_detect.main check        # verify environment + dataset

# Train (augmentation presets: minimal/moderate/aggressive/small_objects/...)
uv run python train.py --run-name v1 --epochs 50 --augmentation aggressive

# Generate a submission with per-class threshold optimization
uv run python predict.py --optimize-threshold
```

See [docs/QUICKSTART.md](docs/QUICKSTART.md) for the 5-minute walkthrough and
[docs/USAGE.md](docs/USAGE.md) for the full Python API and CLI reference.

## Design Notes

A few domain-specific choices that shaped the augmentation presets:

- **No vertical flips.** Plants grow upward; flipped images are physically implausible
  training signal.
- **Conservative hue shifts.** Green is the diagnostic color for healthy plants —
  aggressive hue augmentation manufactures dead-looking weeds that don't exist in the
  test distribution.
- **High mosaic probability.** Mosaic creates natural scale variation and materially
  helps small-object classes like Carpetweed.
- **Per-class confidence thresholds.** Small ground-hugging Carpetweed calibrates very
  differently from tall, distinctive Palmer Amaranth; optimizing thresholds per class
  (F1 on validation) is a cheap, rule-legal mAP gain.

## Documentation

| Document | Contents |
|---|---|
| [docs/QUICKSTART.md](docs/QUICKSTART.md) | 5-minute setup-to-submission walkthrough |
| [docs/USAGE.md](docs/USAGE.md) | Full Python API, CLI reference, search spaces, workflows |
| [docs/COMPETITION.md](docs/COMPETITION.md) | Competition rules, dataset, and evaluation details |
| [data/README.md](data/README.md) | Dataset layout, classes, label formats |

## Acknowledgements

- Competition and dataset: Rishikesh Jadhav, Dian He, Gudbrand Tandberg, Paul Endresen,
  and Rebecca McDonald — *The 3LC Cotton Weed Detection Challenge*, Kaggle, 2025.
- [3LC](https://3lc.ai) for the data-centric tooling; [Ultralytics](https://docs.ultralytics.com)
  for YOLOv8.
- [CottonWeedDet12](https://doi.org/10.1016/j.compag.2022.107655) (Dang et al.) for the
  pretraining dataset.

## License

MIT — see [LICENSE](LICENSE).
