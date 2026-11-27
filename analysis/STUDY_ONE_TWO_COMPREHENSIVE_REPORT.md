# ResNet50 Study One, Study Two, and Study Three comprehensive report

## Experimental scope

Study One used the fixed 189/27/55 manifest over the currently public 271
images. Study Two used the fixed 2111/308/598 shared manifest over 3,017
augmented images. Study Three used the fixed 1089/159/309 group manifest over
1,557 Kaggle v1 images. These are reproductions based on the closest current
public implementations; none is claimed as an exact reconstruction of an
unpublished paper split.

## Main findings

1. **Stage A optimizer behavior under `/255`.** Study One best-validation Test
   accuracy was 100.00% for Adam, 50.91% for SGD, and 90.91% for RMSprop;
   Defect Recall was 100.00%, 100.00%, and 82.14%, respectively. SGD's best
   checkpoint predicted every image as Defect and its final checkpoint every
   image as Normal. Study Two best-validation Test accuracy was 69.06% for
   Adam and 66.89% for both SGD and RMSprop. Corresponding Defect Recall was
   6.57%, 0%, and 0%: SGD and RMSprop predicted every Test image as Normal.
   Study Three accuracy was 83.82%, 68.28%, and 79.94%; corresponding Defect
   Recall was 81.70%, 47.06%, and 74.51%. No Study Three optimizer collapsed
   to one class. The AM3d Study Three workbooks report 79.61%, 64.08%, and
   83.82% with the same split totals, but do not expose per-image paths, so the
   differences are not interpreted as gains.
2. **Official preprocessing.** Study One Stage B produced perfect Test
   classification for all three seeds and mean Test loss 0.002148 ± 0.002004.
   Study Two Stage B produced 0.992754 ± 0.000965 Test accuracy, 0.978114 ±
   0.002916 Defect Recall, and loss 0.057089 ± 0.012475. The seed42 A1/B1
   comparison uses identical starting model tensors, but remains specific to
   the fixed split.
   Study Three Stage B produced 0.991370 ± 0.004943 Test accuracy, 0.989107 ±
   0.009984 Defect Recall, and loss 0.020450 ± 0.005358. Its controlled seed42
   B−A change was +0.152104 accuracy and −0.298594 loss.
3. **Partial fine-tuning.** Study One C1 did not improve accuracy because both
   branches were already perfect, but reduced paired Test loss by 0.001483 ±
   0.001720. In Study Two the fixed-endpoint C1−C0 difference was accuracy
   0.002230 ± 0.003481 and loss −0.025514 ± 0.015362. These are paired in-split
   differences, not evidence of external generalization.
   Study Three's fixed-endpoint C1−C0 difference was accuracy 0.005394 ±
   0.001868 and loss −0.021081 ± 0.006271. C1 improved Test accuracy in all
   three pairs, but Validation accuracy decreased for seed42 and was unchanged
   for seeds43/44; the result is a small in-split gain, not proof of better
   external generalization.
4. **Parameter and measured-time cost.** C1 exposes 15,084,738 trainable
   parameters versus 131,266 for C0 (114.91×). This ratio must not be treated
   as a runtime multiplier. Recorded mean C1/C0 wall times were 51.7/47.0
   seconds in Study One and 156.0/134.3 seconds in Study Two, approximately
   10% and 16% longer. Study Three means were 98.0/88.3 seconds, approximately
   10.9% longer. The measurements include the local pipeline and are not
   hardware-independent compute benchmarks. Its complete 12-run pipeline took
   36.05 minutes of summed run wall time.

## Leakage and validity

Study Two has the dominant validity limitation: all 197 filename/source-index
augmentation families cross Train/Validation/Test, covering every image. This
is strong evidence that variants of a common source can occur in different
splits. It can inflate accuracy and suppress apparent seed variance. No exact
file duplicates were found, and without the augmentation-generation map the
same-source relation is not absolute proof; confirmed split membership and
naming evidence must be distinguished from inferred lineage.

Study One does not carry this augmentation-family-wide evidence, but its
55-image Test set makes point estimates unstable. Cross-study accuracy
differences cannot be attributed solely to model or preprocessing because
dataset composition and leakage structure differ.

Study Three has no exact duplicate files and its split path sets are disjoint.
However, public filenames do not provide a reliable original-image or
augmentation-family identifier. Same-source leakage is therefore an unresolved
risk rather than confirmed evidence, and the shared split cannot be called
leakage-free.

## Defensible conclusion

Official ResNet50 preprocessing is the preferred implementation setting.
Partial conv5 fine-tuning is reportable as a fixed-budget paired experiment,
with a small and seed-sensitive in-split loss benefit. Very high Study Two
and Study Three shared-split performance is not a reliable deployment estimate
until evaluated on a provenance-grouped or genuinely independent holdout. A
future leakage-controlled split would be a separate experiment, not a
replacement of the completed runs.

## Source reports

- Study One: `analysis/STUDY_ONE_A_B_C_REPORT.md`
- Study Two audit: `analysis/STUDY_TWO_DATA_AUDIT.md`
- Study Two results: `analysis/study_two/STUDY_TWO_RESULTS.md`
- Study Three audit: `analysis/STUDY_THREE_DATA_AUDIT.md`
- Study Three results: `analysis/study_three/STUDY_THREE_RESULTS.md`

