# ResNet50 Transfer Learning for 3D-Printed Defect Detection

This repository contains the ResNet50 contribution to the IDAT7215 group
project on transfer-learning-based defect detection. It reproduces the closest
current public implementations for Study One, Study Two, and Study Three, then compares
official preprocessing and controlled partial fine-tuning.

The original `AM3d` source, `AMdataset` images, and Study Three Kaggle images
are not redistributed. Fixed
group manifests are used so model comparisons refer to the same image files.
Because the paper's original per-image split is not public, these experiments
are not claimed as exact reconstructions of the paper split.

## Experimental design

All three studies use 224×224 RGB images, ImageNet ResNet50, and the original head:
4×4 average pooling, Flatten, Dense(64, ReLU), Dropout(0.5), and Dense(2,
softmax). Labels are `0 = Defect` and `1 = Normal`.

| Stage | Configuration | Runs per study |
|---|---|---:|
| A | Frozen backbone, `/255`, Adam/SGD/RMSprop, seed42, 50 epochs | 3 |
| B | Frozen backbone, official ResNet50 preprocessing, Adam, seeds42/43/44, 50 epochs | 3 |
| C0 | Continue each B best-validation checkpoint frozen, Adam 1e-5, 10 epochs | 3 |
| C1 | Same B start; unfreeze `conv5_*`, freeze all BatchNorm, Adam 1e-5, 10 epochs | 3 |

Study One uses the fixed 189/27/55 manifest and batch size 30. Study Two uses
the fixed 2111/308/598 manifest and batch size 50. Study Three uses the fixed
1089/159/309 manifest and batch size 30. Each C0/C1 pair has the same
starting weights, data order, update count, and fixed tenth-epoch endpoint.
Checkpoint selection uses validation loss only.

## Core results

The tables report Test metrics. Stage A is the single seed42 best-validation
checkpoint. Stage B is the mean ± sample SD of three best-validation
checkpoints. C0/C1 are the mean ± sample SD at the fixed tenth additional
epoch, not a test-selected checkpoint.

### Study One — 271 public images

| Stage | Optimizer/branch | Accuracy | Defect recall | ROC-AUC | Loss |
|---|---|---:|---:|---:|---:|
| A | Adam | 100.00% | 100.00% | 1.0000 | 0.3797 |
| A | SGD | 50.91% | 100.00% | 0.1157 | 0.7068 |
| A | RMSprop | 90.91% | 82.14% | 0.9980 | 0.6134 |
| B | Official frozen | 100.00% ± 0 | 100.00% ± 0 | 1.0000 ± 0 | 0.002148 ± 0.002004 |
| C0 | Frozen continuation | 100.00% ± 0 | 100.00% ± 0 | 1.0000 ± 0 | 0.001874 ± 0.001553 |
| C1 | Partial fine-tuning | 100.00% ± 0 | 100.00% ± 0 | 1.0000 ± 0 | 0.000392 ± 0.000425 |

SGD's best checkpoint predicted every image as Defect; its final checkpoint
predicted every image as Normal. The 55-image test set is too small for tiny
accuracy differences to be treated as stable generalization estimates.

### Study Two — 3,017 augmented images

| Stage | Optimizer/branch | Accuracy | Defect recall | ROC-AUC | Loss |
|---|---|---:|---:|---:|---:|
| A | Adam | 69.06% | 6.57% | 0.9219 | 0.4742 |
| A | SGD | 66.89% | 0.00% | 0.5012 | 0.6346 |
| A | RMSprop | 66.89% | 0.00% | 0.8842 | 0.5473 |
| B | Official frozen | 99.28% ± 0.10% | 97.81% ± 0.29% | 0.9941 ± 0.0015 | 0.057089 ± 0.012475 |
| C0 | Frozen continuation | 99.33% ± 0 | 97.98% ± 0 | 0.9941 ± 0.0015 | 0.052521 ± 0.007147 |
| C1 | Partial fine-tuning | 99.55% ± 0.35% | 98.65% ± 1.05% | 0.9966 ± 0.0014 | 0.027008 ± 0.017450 |

Under `/255`, SGD and RMSprop predicted every test image as Normal, while Adam
detected only 13 of 198 Defect images. Official preprocessing removed this
class-collapse failure. C1 reduced test loss in all three pairs, but seed43
lost one correct Defect classification, so the classification gain was not
consistent across seeds.

![Study Two Stage A confusion matrices](analysis/study_two/stage_a_confusion_matrices_best_validation.png)

![Study Two Stage B confusion matrices](analysis/study_two/stage_b_confusion_matrices_best_validation.png)

![Study Two Stage C paired test loss](analysis/study_two/stage_c_paired_test_loss.png)

### Study Three — 1,557 Kaggle v1 images

| Stage | Optimizer/branch | Accuracy | Defect recall | ROC-AUC | Loss |
|---|---|---:|---:|---:|---:|
| A | Adam | 83.82% | 81.70% | 0.9401 | 0.3218 |
| A | SGD | 68.28% | 47.06% | 0.6926 | 0.6771 |
| A | RMSprop | 79.94% | 74.51% | 0.9271 | 0.4207 |
| B | Official frozen | 99.14% ± 0.49% | 98.91% ± 1.00% | 0.999819 ± 0.000087 | 0.020450 ± 0.005358 |
| C0 | Frozen continuation | 99.35% ± 0 | 99.56% ± 0.38% | 0.999797 ± 0.000115 | 0.022135 ± 0.005282 |
| C1 | Partial fine-tuning | 99.89% ± 0.19% | 99.78% ± 0.38% | 1.000000 ± 0 | 0.001054 ± 0.001380 |

No Stage A optimizer collapsed to one class. In the exact-initialization
seed42 comparison, official preprocessing raised Test accuracy by 15.21
percentage points and reduced loss by 0.298594. At the fixed endpoint, paired
C1−C0 Test accuracy was +0.54 ± 0.19 percentage points and loss was −0.021081
± 0.006271. C1 improved Test accuracy in all three pairs, while Validation
accuracy decreased by one image for seed42 and was unchanged for seeds43/44.

![Study Three Stage A confusion matrices](analysis/study_three/stage_a_confusion_matrices_best_validation.png)

![Study Three Stage B confusion matrices](analysis/study_three/stage_b_confusion_matrices_best_validation.png)

![Study Three Stage C paired test loss](analysis/study_three/stage_c_paired_test_loss.png)

## Conclusions and limitations

Official ResNet50 preprocessing is the preferred setting. Partial fine-tuning
exposes 15,084,738 trainable parameters versus 131,266 for C0 (114.91×), but
parameter count is not a direct measure of wall-clock cost. On the recorded
hardware, mean C1/C0 wall times were 51.7/47.0 seconds in Study One,
156.0/134.3 seconds in Study Two, and 98.0/88.3 seconds in Study Three—about
10%, 16%, and 10.9% longer, respectively. They include
the local training/evaluation pipeline and are not universal GPU benchmarks.

Study Two has a more important validity limitation. No exact duplicate files
were found, but all 197 filename/source-index augmentation families cross at
least one Train/Validation/Test boundary and all 3,017 images are involved.
This is strong evidence that variants of a common source can occur in different
splits. The original augmentation map is unavailable, so lineage is strongly
supported rather than cryptographically proven. Near-perfect shared-split
performance must not be presented as leakage-free deployment performance.

Study Three has no exact duplicates and its three file sets are disjoint, but
the public filenames do not identify dependable original-image or augmentation
families. Same-source leakage is therefore an unresolved risk rather than
confirmed evidence. Cross-study score differences also mix dataset composition
and leakage structure, so they are not direct model-improvement estimates.

## Repository structure

```text
.
├── README.md
├── pyproject.toml
├── data/                 # manifest provenance and verified download instructions
├── docs/                 # setup, dependencies, and reproducibility rules
├── resnet50_repro/       # model/data/evaluation utilities
├── scripts/              # GPU launcher and resumable pipelines
├── analysis/             # final reports, aggregate CSV tables, and figures
├── train.py
├── evaluate.py
└── *_test.py             # GPU and protocol smoke tests
```

See [the running guide](docs/RUNNING.md),
[the reproducibility contract](docs/REPRODUCIBILITY.md), and the
[combined three-study report](analysis/STUDY_ONE_TWO_COMPREHENSIVE_REPORT.md).

## Data and dependencies

The repository excludes image datasets, manifest CSV files, model weights, raw
run directories, training backups, caches, and local environments. The exact
manifest sources, SHA-256 values, download commands, and validation procedure
are documented in [data/README.md](data/README.md). Direct dependencies are
pinned in `pyproject.toml`; no `uv.lock` is included.

## AI-assisted development statement

AI tools assisted code implementation, debugging, and documentation
organization. The experiment configurations were reviewed, all reported runs
were actually executed, and the published metrics and figures come from the
saved local experiment outputs.

## References

- AM3d public implementation: <https://github.com/mahsan2/AM3d>
- AMdataset: <https://github.com/mahsan2/AMdataset>
- Study Three images: <https://www.kaggle.com/datasets/justin900429/3d-printer-defected-dataset>
- M. Ahsan et al., “Defect analysis of 3D printed object using transfer
  learning approaches,” *Expert Systems with Applications* (2024),
  <https://doi.org/10.1016/j.eswa.2024.124293>

