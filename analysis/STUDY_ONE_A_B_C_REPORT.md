# Study One A/B/C comprehensive report

## Scope and reproducibility statement

This project uses the current public 271-image Dataset One and the fixed shared
189/27/55 manifest (SHA-256
`7f60173b80913c6d01b9c922bf9844768638c515e7146b6fa49d5066c575dace`).
Stage A is therefore reported as **a public-implementation reproduction that is
closest to the original Study One results on the currently available 271
images**, not as an exact reproduction of the paper's unpublished file-level
split. The original author's result artifacts represent 272 images and do not
publish the exact image list or checkpoint-selection rule.

All confusion matrices in this report use rows as true labels and columns as
predictions in `[Defect, Normal]` order. Defect (label 0) is the positive class.
Model selection uses Validation only. Test results were not used to choose
checkpoints, learning rates, preprocessing, or the fine-tuning range.

## Experimental design

| Stage | Purpose | Preprocessing | Backbone | Optimizer | LR | Epochs | Seeds |
|---|---|---|---|---|---:|---:|---|
| A | Closest public-code reproduction | `/255` | Frozen | Adam, SGD, RMSprop | 0.001 | 50 | 42 |
| B | Official-preprocessing control | Keras ResNet50 `preprocess_input` | Frozen | Adam | 0.001 | 50 | 42, 43, 44 |
| C0 | Equal-budget continuation control | Same as B | Frozen | Reinitialized Adam | 0.00001 | +10 | 42, 43, 44 |
| C1 | Partial fine-tuning | Same as B | `conv5_*` trainable; all BN frozen | Reinitialized Adam | 0.00001 | +10 | 42, 43, 44 |

All stages use ImageNet ResNet50, 224 x 224 images, batch size 30, the original
`4x4 AveragePooling -> Dense(64) -> Dropout(0.5) -> Softmax(2)` head, and the
same fixed manifest. C0 and C1 for each seed start from the corresponding B
best-validation-loss checkpoint and have identical data order and update count.
The prespecified C-stage primary endpoint is the final, tenth additional epoch.

## Stage A results

### Test set at the best-validation checkpoint

| Optimizer | Accuracy | Precision | Defect recall | Specificity | F1 | ROC-AUC | Loss | Confusion matrix |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Adam | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.3797 | `[[28,0],[0,27]]` |
| SGD | 0.5091 | 0.5091 | 1.0000 | 0.0000 | 0.6747 | 0.1157 | 0.7068 | `[[28,0],[27,0]]` |
| RMSprop | 0.9091 | 1.0000 | 0.8214 | 1.0000 | 0.9020 | 0.9980 | 0.6134 | `[[23,5],[0,27]]` |

The selected epochs were Adam 50, SGD 1, and RMSprop 50. At the final epoch,
Adam and RMSprop have the same test metrics shown above. SGD predicts every
test image as Normal, giving accuracy 0.4909, Defect recall and F1 of 0, loss
0.6933, and confusion matrix `[[0,28],[0,27]]`. Thus SGD exhibits clear
single-class collapse at both reported endpoints (all Defect at its selected
checkpoint and all Normal at epoch 50).

### Comparison with original-author artifacts

| Optimizer | Accuracy | Precision | Defect recall | Specificity | F1 | ROC-AUC | Loss | Confusion matrix |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Adam | 0.9273 | 1.0000 | 0.8571 | 1.0000 | 0.9231 | 1.0000 | Not reported | `[[24,4],[0,27]]` |
| SGD | 0.4909 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.9087 | Not reported | `[[0,28],[0,27]]` |
| RMSprop | 0.8545 | 1.0000 | 0.7143 | 1.0000 | 0.8333 | 1.0000 | Not reported | `[[20,8],[0,27]]` |

These differences are descriptive only. The dataset count and exact split are
not identical, so the accuracy gaps must not be described as improvement over
the paper. Stage A wall-clock times were 134, 143, and 148 seconds for Adam,
SGD, and RMSprop respectively.

## Stage B results

Stage B changes only the preprocessing to the official ResNet50 function while
keeping the fixed split, frozen backbone, head, optimizer, learning rate, batch
size, and 50-epoch budget. For seed 42, all 322 tensors in the A-Adam and B
initial checkpoints are exactly equal (maximum absolute difference 0), so that
pair isolates preprocessing at initialization.

All three B seeds classify every Train, Validation, and Test image correctly at
both the best-validation and final checkpoints. Best-validation Test results:

| Metric | Mean | Sample SD |
|---|---:|---:|
| Accuracy | 1.000000 | 0.000000 |
| Precision | 1.000000 | 0.000000 |
| Defect recall | 1.000000 | 0.000000 |
| Specificity | 1.000000 | 0.000000 |
| F1 | 1.000000 | 0.000000 |
| ROC-AUC | 1.000000 | approximately 0 |
| Loss | 0.002148 | 0.002004 |

Best-validation-loss epochs were 49, 48, and 50 for seeds 42, 43, and 44.
Run times were 135, 160, and 162 seconds (457 seconds total). In the seed-42
paired comparison, A and B both classify all 55 Test images correctly, while
Test cross-entropy falls from 0.379740 to 0.004462. This supports the official
preprocessing as the stronger implementation on this split, but does not prove
external generalization.

## Stage C implementation checks

The batch-30 C1 smoke test ran on `/physical_device:GPU:0` with a measured peak
GPU allocation of 507.25 MiB, so no batch-size reduction was needed. C1 has
15,084,738 trainable and 8,634,240 non-trainable parameters. In one optimizer
step, all 20 expected trainable backbone variables changed, all 298 frozen
backbone variables remained unchanged, all 212 BatchNormalization variables
and moving statistics remained unchanged, and all four head variables changed.
The backbone is called with `training=False`, keeping BatchNormalization in
inference mode.

The checkpoint audit found exact equality for all 322 model tensors in every
B-vs-C0, B-vs-C1, and C0-vs-C1 starting comparison for all three seeds
(maximum absolute difference 0). Thus each pair really starts from the same
B checkpoint; Adam is reinitialized separately as prespecified.

| Branch | Trainable parameters | Non-trainable parameters | Total |
|---|---:|---:|---:|
| C0 Frozen continuation | 131,266 | 23,587,712 | 23,718,978 |
| C1 Partial fine-tuning | 15,084,738 | 8,634,240 | 23,718,978 |

C1 exposes about 114.91 times as many trainable parameters as C0.

## Stage C fixed-endpoint results

All B-start, C0, and C1 models retain perfect Train, Validation, and Test
classification: Accuracy, Precision, Defect recall, Specificity, F1, and
ROC-AUC are effectively 1.0, with Test confusion matrix
`[[28,0],[0,27]]`. The discriminating endpoint is therefore cross-entropy
loss, not accuracy.

### Test loss by seed

| Seed | B start | C0 epoch 10 | C1 epoch 10 | C1 - C0 |
|---:|---:|---:|---:|---:|
| 42 | 0.004461779 | 0.003666438 | 0.000237702 | -0.003428736 |
| 43 | 0.001014533 | 0.001039969 | 0.000871923 | -0.000168045 |
| 44 | 0.000966661 | 0.000916981 | 0.000065515 | -0.000851466 |

### Mean and sample SD across seeds

| Endpoint | Train loss | Validation loss | Test loss |
|---|---:|---:|---:|
| B start | 0.000633469 +/- 0.000433873 | 0.000856162 +/- 0.000736694 | 0.002147658 +/- 0.002004231 |
| C0 epoch 10 | 0.000570786 +/- 0.000409081 | 0.000846044 +/- 0.000806793 | 0.001874463 +/- 0.001553114 |
| C1 epoch 10 | 0.000046751 +/- 0.000053125 | 0.000059780 +/- 0.000069677 | 0.000391714 +/- 0.000424692 |

The mean paired C1-C0 Test loss difference is -0.001482749 with sample SD
0.001719568; all three differences favor C1. The corresponding paired
differences in Accuracy, Precision, Defect recall, Specificity, and F1 are all
zero because both branches already achieve the classification ceiling.

### Time and training behavior

| Seed | C0 time (s) | C1 time (s) |
|---:|---:|---:|
| 42 | 43 | 49 |
| 43 | 45 | 52 |
| 44 | 53 | 54 |
| Mean | 47.00 | 51.67 |

Total sequential C-stage wall time was 296 seconds (4.93 minutes). On this very
small dataset, C1 took about 10% longer despite its much larger trainable state.

No branch loses a correct classification, and the Validation loss curves show
no sustained end-of-run deterioration within the ten-epoch budget. C1 is less
smooth than C0: seed 42 has a marked transient Validation-loss spike around
additional epoch 4, and seed 43 is also elevated at its first additional epoch,
but both recover well before the fixed endpoint while Validation Accuracy stays
at 1.0. C1 lowers the fixed-endpoint loss for every paired seed, including on
Test, so it provides a reproducible **in-split cross-entropy/confidence benefit**
under this protocol.
It does not provide an accuracy gain, because Stage B is already at 100%.
The extremely small C1 losses also indicate saturation and increasingly
confident predictions. They are not, by themselves, proof of better calibration
or external generalization; a grouped or independent-object test is required
for that claim. With only three seeds evaluated on one shared Test set, paired
loss differences should remain descriptive rather than be presented as a
formal significance result.

## Overall Study One conclusion

1. The original `/255` pipeline is optimizer-sensitive: Adam succeeds,
   RMSprop is weaker, and SGD collapses to one class.
2. Official ResNet50 preprocessing is the clearest implementation-level gain:
   all three B seeds reach perfect classification with substantially lower loss.
3. Partial `conv5_*` fine-tuning preserves perfect classification and reduces
   fixed-budget cross-entropy relative to the paired frozen continuation for
   all three seeds, but yields no measurable accuracy benefit on this split.
4. The fixed image-level split is small and may contain closely related printing
   frames. Results characterize this public split and must not be generalized
   to unseen printed objects without a stronger evaluation design.

## Study Two minimum viable experiment matrix (not started)

Before training, perform a read-only audit of Dataset Two and its proposed
manifest: verify image counts, labels, hashes, augmented-source families, exact
duplicates, near-duplicates, and whether related augmentations cross splits.
Freeze and publish the manifest before any model run. If the existing group
manifest is used for cross-model comparability, explicitly report any
augmentation-family leakage limitation. A grouped-by-source split, if created,
is a separate generalization experiment and must not be mixed with the shared
manifest results.

Recommended minimum matrix:

| Phase | Setting | Seeds / pairs | Runs | Purpose |
|---|---|---:|---:|---|
| S2-A | Frozen, `/255`, Adam 0.001, 50 epochs | seed 42 | 1 | Closest public-code ResNet50 anchor |
| S2-B | Frozen, official preprocessing, Adam 0.001, 50 epochs | 42, 43, 44 | 3 | Robust official-preprocessing baseline |
| S2-C0 | From each S2-B best-validation checkpoint; frozen, Adam 0.00001, +10 epochs | 42, 43, 44 | 3 | Equal-budget continuation control |
| S2-C1 | Same starts/order/budget; `conv5_*` unfrozen and BN frozen, Adam 0.00001, +10 epochs | 42, 43, 44 | 3 | Paired partial fine-tuning |
| **Total** |  |  | **10** |  |

Use the exact same batch size in each S2-C0/C1 pair after a batch-30 smoke test.
Keep the tenth continuation epoch as the primary endpoint. The two additional
S2-A optimizer runs (SGD and RMSprop, seed 42) are optional and should be added
only if the course report requires a full three-optimizer Study Two reproduction;
that extension raises the total from 10 to 12 runs. This design reuses the
Study One conclusion that Adam is the appropriate main optimizer while retaining
one paper-compatible anchor and a rigorous paired fine-tuning control.

## Reproducibility artifacts

- `analysis/stage_a/`: Stage A metrics, original-author comparison, curves, and
  confusion matrices.
- `analysis/stage_b/`: Stage B per-seed tables, mean/sample-SD summaries, paired
  A/B audit, curves, and confusion matrices.
- `analysis/stage_c/stage_c_metrics.csv`: B-start/C0/C1 metrics for every split.
- `analysis/stage_c/stage_c_mean_sd.csv`: multi-seed mean and sample SD.
- `analysis/stage_c/stage_c_paired_differences.csv`: seed-level paired effects.
- `analysis/stage_c/stage_c_initial_weight_audit.csv`: exact-start audit.
- `analysis/stage_c/partial_finetune_smoke_test.json`: GPU, memory, parameter,
  update, and BatchNormalization checks.
- `analysis/stage_c/validation_accuracy_curves.png`,
  `validation_loss_curves.png`, `paired_test_loss.png`, and
  `confusion_matrices_final.png`: C-stage figures.
- `runs/C0-frozen-seed*/` and `runs/C1-partial-seed*/`: complete configs,
  histories, logs, checkpoints, prediction CSV files, backup state, and
  completion markers.
