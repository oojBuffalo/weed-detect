# Data

Datasets used by this project. Images, dataset archives, and other binaries are stored
with **Git LFS** — run `git lfs pull` after cloning to materialize them.

## Layout

```
data/
├── dataset.yaml            # YOLO dataset config (paths, 3 classes)
├── sample_submission.csv   # Kaggle submission format example
├── train/
│   ├── images/             # 542 training images
│   ├── labels/             # YOLO-format labels (competition-provided, intentionally noisy)
│   └── labels_autodistill_grounding_dino/
│                           # Independent auto-labels from Grounding DINO (autodistill),
│                           # used to audit the provided annotations
├── val/
│   ├── images/             # 133 validation images
│   └── labels/
├── test/
│   └── images/             # 170 test images (labels withheld by the competition)
└── external/               # Public cotton-weed datasets (split archives, LFS)
    ├── det3/               # CottonWeedDet3
    ├── det12/              # CottonWeedDet12 — used for backbone pretraining
    └── det15/              # CottonWeedID15
```

## Competition Dataset

From the [3LC Cotton Weed Detection Challenge](https://kaggle.com/competitions/the-3lc-cotton-weed-detection-challenge).

**Classes:**

| ID | Class | Notes |
|----|-------|-------|
| 0 | Carpetweed (*Mollugo verticillata*) | Small, mat-forming, blends with soil |
| 1 | Morning Glory (*Ipomoea* spp.) | Climbing vine, complex box shapes |
| 2 | Palmer Amaranth (*Amaranthus palmeri*) | Herbicide-resistant, resembles cotton seedlings early |

**Label format:** standard YOLO — one line per object,
`<class_id> <x_center> <y_center> <width> <height>`, all coordinates normalized to [0, 1].

The provided labels intentionally include real-world imperfections (missed weeds,
confused classes, inconsistent boxes); improving them is part of the challenge. See
[docs/COMPETITION.md](../docs/COMPETITION.md) for full rules and the submission format.

## External Datasets

Split archives under `external/` (reassemble with `cat <name>.part-* > <name>` before
extracting):

- **CottonWeedDet12** — 12-class cotton weed detection dataset
  ([Dang et al.](https://doi.org/10.1016/j.compag.2022.107655)); used to pretrain a
  domain-adapted YOLOv8n backbone (`runs/pretrain/cottonweed12/`).
- **CottonWeedDet3** / **CottonWeedID15** — related public datasets gathered for
  additional pretraining/analysis experiments.

These datasets belong to their respective authors and are redistributed here only for
reproducibility of this project's experiments.
