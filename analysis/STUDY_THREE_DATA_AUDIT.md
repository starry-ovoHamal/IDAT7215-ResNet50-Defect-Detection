# Study Three data audit

## Scope and sources

This audit covers only Study Three. The images were obtained from Kaggle
dataset version 1, `justin900429/3d-printer-defected-dataset`. The fixed split
was copied unchanged from the group repositories:

- RachelYim67: `results_efficientnetv2m/three/split.csv`
- guoBaoRou308: `splits/three.csv`

The two public files are byte-identical. Their SHA-256 is
`41540b00172af47a193fc5b358d9207485605a23f58ebbe2ad7e50dbb4a36d81`.
The split is used as an immutable local input and is not redistributed here.

## Verified contents

| Item | Verified value |
|---|---:|
| Total JPEG files | 1,557 |
| Defect (`defected`, class 0) | 759 |
| Normal (`no_defected`, class 1) | 798 |
| Train | 1,089 (528 Defect, 561 Normal) |
| Validation | 159 (78 Defect, 81 Normal) |
| Test | 309 (153 Defect, 156 Normal) |

All 1,557 relative paths are unique, exist under the expected two class
directories, and have the expected label. Every image SHA-256 matches the
public Xception `splits/assets_manifest.csv`. The Kaggle v1 archive SHA-256
used locally was
`a24229ab7f3f4802fb7e0316b373f2b915b1faf30b00c45143479eacfaab9bcd`.

## Duplicate and leakage checks

- No byte-identical images occur within or across Train, Validation, and Test.
- The three split path sets are disjoint and together cover all 1,557 files.
- Directory names and filename stems describe defect categories and numeric
  indices. They do not expose a dependable original-image or augmentation
  family identifier.
- Consequently, the audit found no confirmed file-level leakage, but it also
  cannot prove that visually related or same-source images are confined to one
  split. Same-source leakage remains an unresolved provenance risk.

Visual similarity alone was not treated as proof of common origin. A
family-grouped split would require authoritative source/augmentation mapping
that is absent from the public files.

## Protocol decision

The project uses the exact public 1089/159/309 group split to preserve
file-level comparability with Rachel's EfficientNetV2M and the Xception
project. It does not randomly resplit the data. Batch size 30 matches the
public group Study Three configuration. The group implementation recorded 30
epochs, whereas this project's previously approved uniform A/B protocol uses
50 epochs; that difference is disclosed and the result is not called an exact
paper reproduction.

Labels remain `0 = Defect`, `1 = Normal`. No online augmentation is added.
Checkpoint selection uses Validation only, and Test is never used for model or
hyperparameter selection.
