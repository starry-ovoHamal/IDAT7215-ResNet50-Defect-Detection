# Fixed manifests

The public repository does not redistribute the manifest CSV files or AMdataset
images. This document records the exact sources, hashes, expected contents, and
validation procedure needed to reproduce the fixed group splits. Both source
CSV files use `path,label,class_id,split`, relative image paths, and the class
convention `0 = Defect`, `1 = Normal`.

## Study One

- File: `study_one_split.csv`
- SHA-256: `7f60173b80913c6d01b9c922bf9844768638c515e7146b6fa49d5066c575dace`
- Records: 271 plus one header row
- Train/Validation/Test: 189/27/55
- Classes: 136 Defect, 135 Normal
- Dataset paths are relative to `../AMdataset/dataset`.
- Source: RachelYim67 group repository,
  [`results/one/split.csv`](https://raw.githubusercontent.com/RachelYim67/IDAT7215-3D-Defect-Detection/main/results/one/split.csv).

The file is copied unchanged from the group-shared public split. It is the
closest public implementation split used by this project, not a claim about
the paper's unpublished original per-image split.

## Study Two

- File: `study_two_split.csv`
- SHA-256: `37e80607064497b5c58237714541a99acf32c8d53fcf42f78f712cbd08f8947d`
- Records: 3,017 plus one header row
- Train/Validation/Test: 2,111/308/598
- Classes: 947 Defect, 2,070 Normal
- Dataset paths are relative to `../AMdataset/Augmented_data`.
- Source: RachelYim67
  [`results_efficientnetv2m/two/split.csv`](https://raw.githubusercontent.com/RachelYim67/IDAT7215-3D-Defect-Detection/main/results_efficientnetv2m/two/split.csv);
  the Xception repository's
  [`splits/two.csv`](https://raw.githubusercontent.com/guoBaoRou308/IDAT7215-Xception/main/splits/two.csv)
  is the same Git blob.

This shared split supports file-level group comparison, but the data audit
found strong augmentation-family leakage evidence. Read
`analysis/STUDY_TWO_DATA_AUDIT.md` before interpreting its metrics.

## Acquire and verify

Run from the repository root:

```bash
curl -L \
  https://raw.githubusercontent.com/RachelYim67/IDAT7215-3D-Defect-Detection/main/results/one/split.csv \
  -o data/study_one_split.csv
curl -L \
  https://raw.githubusercontent.com/RachelYim67/IDAT7215-3D-Defect-Detection/main/results_efficientnetv2m/two/split.csv \
  -o data/study_two_split.csv

sha256sum data/study_one_split.csv data/study_two_split.csv
./scripts/run_gpu.sh validate_manifest.py
```

The hashes must exactly match those listed above before training. The Study
Two smoke test and trainer additionally validate the Study Two manifest against
`../AMdataset/Augmented_data`.

## Redistribution status

The AMdataset, RachelYim67, and Xception repositories were publicly readable
when checked on 2026-11-25, but none exposed a repository license through
GitHub or included a top-level license file. Public readability alone is not
an explicit redistribution grant. The manifests contain no image bytes or
personal data and are useful for reproducibility, but no explicit
redistribution permission was confirmed. They are therefore downloaded from
their original public locations by the user rather than committed here.

The validation code checks fields, paths, labels, exact counts, duplicate
paths, and full coverage. The downloaded manifests must not be modified or
randomly regenerated.

