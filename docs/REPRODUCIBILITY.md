# Reproducibility contract

## Fixed inputs

- Study One manifest: `data/study_one_split.csv`, 189/27/55
- Study Two manifest: `data/study_two_split.csv`, 2111/308/598
- Study Three manifest: `data/study_three_split.csv`, 1089/159/309
- Class convention: `0 = Defect`, `1 = Normal`
- Image size: 224×224 RGB, bilinear resize
- No online data augmentation

The manifests are immutable inputs. Training does not randomly resplit the
data. A shared seed does not substitute for a shared file-level manifest.

## Model

- ImageNet ResNet50 with `include_top=False`
- Original head: AveragePooling2D(4×4), Flatten, Dense(64, ReLU),
  Dropout(0.5), Dense(2, softmax)
- A and B: frozen backbone
- C0: frozen continuation
- C1: unfreeze `conv5_*`; keep all BatchNormalization layers frozen and run
  the backbone's BatchNormalization in inference mode

## Training matrix

- A: Adam/SGD/RMSprop, learning rate 0.001, seed42, 50 epochs
- B: Adam, learning rate 0.001, seeds42/43/44, 50 epochs
- C0/C1: newly initialized Adam, learning rate 1e-5, same B checkpoint per
  seed, 10 additional epochs
- Batch size: Study One 30; Study Two 50; Study Three 30

The A1/A2/A3/B-seed42 model tensors start identically. Each seed's C0 and C1
branches start from exactly the same B best-validation model tensors. Optimizer
state is intentionally reinitialized for C0/C1.

## Selection and reporting

- Best checkpoint selection uses validation loss only.
- Test data is never used to select a checkpoint, preprocessing rule, learning
  rate, or unfreezing range.
- Both best-validation and final checkpoints are evaluated and kept distinct.
- C0/C1's primary endpoint is the fixed tenth additional epoch; no test-based
  retuning is performed.
- Three-seed summaries report arithmetic mean and sample SD (`ddof=1`).
- Confusion matrices use rows=true and columns=predicted in class order 0,1.
- Prediction CSV schema is
  `path,label,prediction,probability_0,probability_1`.

## Determinism and limitations

Python, NumPy, and TensorFlow seeds are set, and deterministic TensorFlow
operations are requested. Exact bitwise reproduction can still depend on GPU,
driver, CUDA/cuDNN, TensorFlow build, and filesystem/runtime behavior.

Study One is small and uses a 55-image test set. Study Two's public shared
split has strong augmentation-family leakage evidence. Study Three has no
exact duplicate files, but public provenance is insufficient to identify or
exclude same-source families across splits. None of these limitations can be
repaired by reporting more decimal places; see the audit and comprehensive
reports for the correct interpretation.

