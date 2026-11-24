# Study Two ResNet50 results

## Integrity and protocol

All 12 runs passed the artifact gate: completion marker, 50/10-epoch history, config, best/final/latest weights, metrics, six prediction CSV files, logs, recovery metadata, GPU record, fixed manifest SHA-256 and exact 2111/308/598 row counts. Paired initial weights were byte-value identical for A1/A2/A3/B-seed42 and for every B-best/C0/C1 seed pair.

Dataset: 3,017 PNG images, fixed split 2,111/308/598, label 0=Defect and 1=Normal. Manifest SHA-256: `37e80607064497b5c58237714541a99acf32c8d53fcf42f78f712cbd08f8947d`.

## Stage A: original `/255` preprocessing

Best-validation checkpoint, test set:

| Optimizer | Accuracy | Precision | Defect recall | Specificity | F1 | ROC-AUC | Loss | Confusion matrix |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Adam | 0.690635 | 1.000000 | 0.065657 | 1.000000 | 0.123223 | 0.921919 | 0.474165 | `[[13,185],[0,400]]` |
| SGD | 0.668896 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 0.501218 | 0.634623 | `[[0,198],[0,400]]` |
| RMSprop | 0.668896 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 0.884167 | 0.547325 | `[[0,198],[0,400]]` |

## Stage B: official ResNet50 preprocessing

Across seeds 42/43/44 at the best-validation checkpoint, test accuracy was 0.992754 ± 0.000965; F1 0.988935 ± 0.001492; ROC-AUC 0.994080 ± 0.001462; loss 0.057089 ± 0.012475 (mean ± sample SD).

The exact-initialization seed42 preprocessing contrast changed best-checkpoint test accuracy by 0.302676, ROC-AUC by 0.073005, and loss by -0.430392 (B official minus A `/255`). This is the controlled preprocessing contrast; the other B seeds quantify seed variability.

Under `/255`, Adam recognized only 13/198 Defect test images at its best checkpoint, while SGD and RMSprop predicted every test image as Normal. Official preprocessing therefore removed a severe class-collapse failure in this controlled seed42 comparison; this is much more than a small calibration change.

## Stage C: paired continuation

At the fixed tenth additional epoch, C0 test accuracy was 0.993311 ± 0.000000 and loss 0.052521 ± 0.007147. C1 test accuracy was 0.995541 ± 0.003481 and loss 0.027008 ± 0.017450.

The paired C1-C0 test difference was accuracy 0.002230 ± 0.003481 and loss -0.025514 ± 0.015362. C1 has 15,084,738 trainable parameters versus C0's 131,266 (114.91×). This parameter ratio is not a runtime multiplier: recorded mean C1/C0 wall times were 156.0/134.3 seconds, approximately 16% longer for C1 on this hardware and pipeline.

C1 reduced test loss in all three pairs and improved mean accuracy by about 0.22 percentage points, but seed43 lost one correctly classified Defect image. Validation classification was unchanged in every pair, with a small mean validation-loss reduction. Thus there is no consistent classification gain and no clear classic overfitting signal within this split; the result is best described as a small, seed-sensitive in-split loss benefit.

## Runtime and interpretation

Pipeline wall time was 76.17 minutes. B-seed42 took 24.55 minutes versus 7.44 minutes for a typical unaffected B run; the approximately 17.11-minute excess matches the recorded host suspension. Excluding that excess gives an approximate active pipeline time of 59.06 minutes. Raw per-run wall times remain preserved in the timing CSV.

Study Two scores are in-split results, not external-generalization estimates. All 197 filename-defined augmentation families cross a split boundary and all 3,017 files are involved; this is strong evidence of same-source augmentation leakage under the public shared split. Because the original augmentation-generation mapping is unavailable, family identity is strongly supported by naming conventions but not cryptographically proven. Consequently, near-perfect results and small loss differences must not be presented as leakage-free model improvements.
