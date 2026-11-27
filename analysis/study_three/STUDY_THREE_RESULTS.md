# Study Three ResNet50 results

## Integrity and protocol

All 12 runs passed the artifact gate: completion marker, 50/10-epoch history, config, best/final/latest weights, metrics, six prediction CSV files, logs, recovery metadata, GPU record, fixed manifest SHA-256 and exact 1089/159/309 row counts. Paired initial weights were byte-value identical for A1/A2/A3/B-seed42 and for every B-best/C0/C1 seed pair.

Dataset: 1,557 JPEG images (759 Defect, 798 Normal), fixed split 1,089/159/309, label 0=Defect and 1=Normal. Manifest SHA-256: `41540b00172af47a193fc5b358d9207485605a23f58ebbe2ad7e50dbb4a36d81`.

## Stage A: original `/255` preprocessing

Best-validation checkpoint, test set:

| Optimizer | Accuracy | Precision | Defect recall | Specificity | F1 | ROC-AUC | Loss | Confusion matrix |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Adam | 0.838188 | 0.850340 | 0.816993 | 0.858974 | 0.833333 | 0.940066 | 0.321773 | `[[125,28],[22,134]]` |
| SGD | 0.682848 | 0.808989 | 0.470588 | 0.891026 | 0.595041 | 0.692622 | 0.677102 | `[[72,81],[17,139]]` |
| RMSprop | 0.799353 | 0.832117 | 0.745098 | 0.852564 | 0.786207 | 0.927120 | 0.420736 | `[[114,39],[23,133]]` |

The original AM3d Study Three ResNet50 workbooks report Test accuracy
0.796117 (Adam), 0.640777 (SGD), and 0.838188 (RMSprop), with the same
1089/159/309 split totals. The workbooks do not expose per-image split paths,
so equal counts do not prove file-level equality and score differences are not
claimed as improvement gains. Their sensitivity treats the Normal class as
positive; this project's Defect Recall consistently treats class 0 as positive.

## Stage B: official ResNet50 preprocessing

Across seeds 42/43/44 at the best-validation checkpoint, test accuracy was 0.991370 ± 0.004943; F1 0.991250 ± 0.005039; ROC-AUC 0.999819 ± 0.000087; loss 0.020450 ± 0.005358 (mean ± sample SD).

The exact-initialization seed42 preprocessing contrast changed best-checkpoint test accuracy by 0.152104, ROC-AUC by 0.059682, and loss by -0.298594 (B official minus A `/255`). This is the controlled preprocessing contrast; the other B seeds quantify seed variability.

All three Stage A confusion matrices contain predictions from both classes; no
single-class collapse occurred. The seed42 A1/B1 comparison isolates
preprocessing because both runs start from byte-identical model weights.

## Stage C: paired continuation

At the fixed tenth additional epoch, C0 test accuracy was 0.993528 ± 0.000000 and loss 0.022135 ± 0.005282. C1 test accuracy was 0.998921 ± 0.001868 and loss 0.001054 ± 0.001380.

The paired C1-C0 test difference was accuracy 0.005394 ± 0.001868 and loss -0.021081 ± 0.006271. C1 has 15,084,738 trainable parameters versus C0's 131,266 (114.91×). This parameter ratio is not a runtime multiplier: recorded mean C1/C0 wall times were 98.0/88.3 seconds, or 10.9% longer for C1 on this hardware and pipeline.

The paired CSV gives every seed-level C1-C0 difference. Interpretation is based on the fixed tenth epoch; no Test result was used for checkpoint or hyperparameter selection.

## Runtime and interpretation

Summed per-run wall time was 36.05 minutes. B-seed42 took 4.47 minutes versus a B43/B44 median of 4.46 minutes. Treating only positive excess as non-compute delay gives an approximate active time of 36.04 minutes; this adjustment does not assign a cause. Raw per-run wall times remain preserved in the timing CSV.

Study Three scores are in-split results, not external-generalization estimates. File-level SHA-256 auditing found no exact duplicates within or across splits. The directory and filename patterns encode defect categories and numeric indices but do not provide a reliable original-source or augmentation-family identifier. Same-source leakage is therefore an unresolved risk, not confirmed evidence; the public split cannot be claimed leakage-free without provenance metadata or a genuinely independent holdout.
