# ResNet50 Study One and Study Two comprehensive report

## Experimental scope

Study One used the fixed 189/27/55 manifest over the currently public 271
images. Study Two used the fixed 2111/308/598 shared manifest over 3,017
augmented images. These are reproductions based on the closest current public
implementations; neither is an exact reconstruction of the paper's unpublished
per-image split.

## Main findings

1. **Stage A optimizer behavior under `/255`.** Study One best-validation Test
   accuracy was 100.00% for Adam, 50.91% for SGD, and 90.91% for RMSprop;
   Defect Recall was 100.00%, 100.00%, and 82.14%, respectively. SGD's best
   checkpoint predicted every image as Defect and its final checkpoint every
   image as Normal. Study Two best-validation Test accuracy was 69.06% for
   Adam and 66.89% for both SGD and RMSprop. Corresponding Defect Recall was
   6.57%, 0%, and 0%: SGD and RMSprop predicted every Test image as Normal.
2. **Official preprocessing.** Study One Stage B produced perfect Test
   classification for all three seeds and mean Test loss 0.002148 ± 0.002004.
   Study Two Stage B produced 0.992754 ± 0.000965 Test accuracy, 0.978114 ±
   0.002916 Defect Recall, and loss 0.057089 ± 0.012475. The seed42 A1/B1
   comparison uses identical starting model tensors, but remains specific to
   the fixed split.
3. **Partial fine-tuning.** Study One C1 did not improve accuracy because both
   branches were already perfect, but reduced paired Test loss by 0.001483 ±
   0.001720. In Study Two the fixed-endpoint C1−C0 difference was accuracy
   0.002230 ± 0.003481 and loss −0.025514 ± 0.015362. These are paired in-split
   differences, not evidence of external generalization.
4. **Parameter and measured-time cost.** C1 exposes 15,084,738 trainable
   parameters versus 131,266 for C0 (114.91×). This ratio must not be treated
   as a runtime multiplier. Recorded mean C1/C0 wall times were 51.7/47.0
   seconds in Study One and 156.0/134.3 seconds in Study Two, approximately
   10% and 16% longer. The measurements include the local pipeline and are not
   hardware-independent compute benchmarks.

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

## Defensible conclusion

Official ResNet50 preprocessing is the preferred implementation setting.
Partial conv5 fine-tuning is reportable as a fixed-budget paired experiment,
with a small and seed-sensitive in-split loss benefit. Very high Study Two
shared-split performance is not a reliable deployment estimate until evaluated
on a family-grouped or genuinely independent holdout. A future leakage-controlled
split would be a separate experiment, not a replacement of the completed runs.

## Source reports

- Study One: `analysis/STUDY_ONE_A_B_C_REPORT.md`
- Study Two audit: `analysis/STUDY_TWO_DATA_AUDIT.md`
- Study Two results: `analysis/study_two/STUDY_TWO_RESULTS.md`

